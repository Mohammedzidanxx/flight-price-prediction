"""Streamlit app for the Flight Price Prediction model (English / Arabic).

Two tabs: a prediction form driven by models/flight_price_pipeline.joblib, and an Insights
tab drawn from models/insights.json, a small precomputed aggregate file. The 24 MB CSV is
never read at runtime, so the app stays fast on Streamlit Community Cloud.
"""

import json
import math
import pathlib

import altair as alt
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = pathlib.Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "flight_price_pipeline.joblib"
INSIGHTS_PATH = BASE_DIR / "models" / "insights.json"

st.set_page_config(
    page_title="Flight Price Prediction | توقع أسعار الطيران",
    page_icon="✈️",
    layout="centered",
)

# Unicode isolates keep money figures reading left to right inside Arabic sentences.
# In an English sentence they change nothing on screen.
def iso(text: str) -> str:
    return f"\u2066{text}\u2069"


TEXT = {
    "en": {
        "title": "✈️ Flight Price Prediction",
        "caption": (
            "Fare estimate for Indian domestic flights, trained on {rows:,} historical "
            "flights. Held-out test R² {r2:.3f}, mean absolute error ₹{mae:,.0f}."
        ),
        "tab_predict": "Predict price",
        "tab_insights": "Insights",
        "airline": "Airline",
        "from": "From",
        "to": "To",
        "departure_time": "Departure time",
        "arrival_time": "Arrival time",
        "stops": "Stops",
        "class": "Cabin class",
        "duration": "Duration (hours)",
        "duration_help": "Total flight time in hours, as in the dataset (2.25 means 2h 15m).",
        "days_left": "Days before departure",
        "days_help": "Days between booking and the flight.",
        "predict": "Predict price",
        "fare": "Estimated fare",
        "same_city": "Choose two different cities: a flight cannot depart from and arrive in the same city.",
        "result": (
            "{airline} · {source} to {destination} · {cabin} · {stops} · "
            "{duration:.2f} h · {days} day(s) before departure"
        ),
        "disclaimer": "Model estimate from historical fares, not a live ticket price.",
        "details": "Model details",
        "shipped": "**Shipped model:** {name}",
        "testset": "**Test set:** {test:,} held-out flights (20% split of {rows:,} rows after removing duplicates)",
        "table": ["| Model | R² | MAE (₹) | RMSE (₹) |", "| --- | --- | --- | --- |"],
        "mean_row": "Predicting the mean fare",
        "features": (
            "Features: airline, source and destination city, departure and arrival time band, "
            "stops, cabin class, duration, days before departure. Row index and flight code are excluded."
        ),
        "insights_intro": (
            "What the data says, measured on {rows:,} flights after removing duplicates. The charts "
            "are drawn from a small precomputed aggregate file, not from the 24 MB CSV."
        ),
        "charts": {
            "price_dist": {
                "title": "Price distribution",
                "x": "Price (₹)",
                "y": "Flights",
                "takeaways": [
                    "{share_under_10k} of fares are under ₹10,000, yet the mean ({price_mean}) is "
                    "almost three times the median ({price_median}).",
                    "The tail is long: the top 10% of fares start at {price_p90}, which is why the "
                    "raw distribution is skewed ({price_skew}).",
                ],
            },
            "price_log": {
                "title": "The same prices on a log scale",
                "x": "log(1 + price)",
                "y": "Flights",
                "takeaways": [
                    "Taking logs pulls the distribution much closer to symmetric: skewness falls from "
                    "{price_skew} to {price_log_skew}.",
                    "The two humps are the two cabin classes: one cluster around log {log_peak_low_log} "
                    "({log_peak_low_price}) and another around log {log_peak_high_log} ({log_peak_high_price}).",
                    "That is the usual argument for modelling log price. The shipped model predicts "
                    "rupees directly, and gradient boosting copes with the skew.",
                ],
            },
            "by_class": {
                "title": "Mean price by cabin class",
                "x": "Cabin class",
                "y": "Mean price (₹)",
                "takeaways": [
                    "Business averages {business_mean} against {economy_mean} in Economy, about "
                    "{class_ratio} times more.",
                    "Cabin class splits the data into two separate price regimes, and it is the "
                    "feature the model leans on hardest.",
                ],
            },
            "by_airline": {
                "title": "Mean price by airline",
                "x": "Airline",
                "y": "Mean price (₹)",
                "takeaways": [
                    "Average fares run from {airline_low_mean} ({airline_low_name}) to "
                    "{airline_high_mean} ({airline_high_name}), a factor of {airline_ratio}.",
                    "Most of that gap is cabin mix: {airline_high_share} of {airline_high_name} rows "
                    "are business class, while the four low-cost carriers sell none.",
                ],
            },
            "by_days": {
                "title": "Mean price by days before departure",
                "x": "Days before departure",
                "y": "Mean price (₹)",
                "takeaways": [
                    "Fares are dearest {dearest_day} days before departure ({dearest_mean} on average) "
                    "and cheapest around {cheapest_day} days out ({cheapest_mean}).",
                    "Booking a month ahead averages {day30_mean}, about {saving_30} less than "
                    "booking two days ahead.",
                    "The trend is real but noisy: correlation {corr_days}.",
                ],
            },
            "by_duration": {
                "title": "Mean price by flight duration",
                "x": "Duration (hours)",
                "y": "Mean price (₹)",
                "takeaways": [
                    "Average fare climbs from {dur_low_mean} on flights under three hours to "
                    "{dur_peak_mean} at {dur_peak_band} hours, then flattens.",
                    "Duration is the strongest of the three numeric columns, at {corr_duration} on "
                    "its own.",
                ],
            },
            "stops_count": {
                "title": "Flights by number of stops",
                "x": "Stops",
                "y": "Flights",
                "takeaways": [
                    "One-stop itineraries are {stops_one_share} of the data and non-stop ones "
                    "{stops_zero_share}; almost nothing has two or more stops.",
                ],
            },
            "stops_mean": {
                "title": "Mean price by number of stops",
                "x": "Stops",
                "y": "Mean price (₹)",
                "takeaways": [
                    "One-stop flights average {stops_one_mean} against {stops_zero_mean} for "
                    "non-stop, which looks backwards until you check cabin mix.",
                    "{stops_one_business} of one-stop rows are business class, against "
                    "{stops_zero_business} of non-stop rows. Stops describe the route, they do not "
                    "cause the fare.",
                ],
            },
            "corr": {
                "title": "Correlation of the numeric columns",
                "takeaway_title": "",
                "takeaways": [
                    "Duration is the only numeric column with a clear linear link to price "
                    "({corr_duration}); days before departure is {corr_days}.",
                    "All of them are weak, so the model needs the categorical columns and their "
                    "interactions. That is why gradient boosting beats a linear model here.",
                ],
            },
        },
    },
    "ar": {
        "title": "✈️ توقع أسعار تذاكر الطيران",
        "caption": (
            "تقدير سعر التذكرة على الرحلات الداخلية في الهند، الموديل متدرّب على {rows:,} رحلة. "
            "على بيانات الاختبار \u2066R² {r2:.3f}\u2069 ومتوسط الخطأ \u2066₹{mae:,.0f}\u2069"
        ),
        "tab_predict": "توقع السعر",
        "tab_insights": "تحليل البيانات",
        "airline": "شركة الطيران",
        "from": "من",
        "to": "إلى",
        "departure_time": "وقت المغادرة",
        "arrival_time": "وقت الوصول",
        "stops": "عدد التوقفات",
        "class": "درجة السفر",
        "duration": "مدة الرحلة (بالساعات)",
        "duration_help": "مدة الرحلة بالساعات كما في البيانات (2.25 يعني ساعتين وربع).",
        "days_left": "عدد الأيام قبل السفر",
        "days_help": "عدد الأيام بين الحجز وموعد الرحلة.",
        "predict": "توقع السعر",
        "fare": "السعر المتوقع",
        "same_city": "اختار مدينتين مختلفتين: الطيارة مش ممكن تقلع وتوصل نفس المدينة.",
        "result": (
            "{airline} · من {source} إلى {destination} · {cabin} · {stops} · "
            "{duration:.2f} ساعة · قبل السفر بـ {days} يوم"
        ),
        "disclaimer": "ده تقدير من أسعار تاريخية، مش سعر تذكرة حقيقي.",
        "details": "تفاصيل الموديل",
        "shipped": "**الموديل المستخدم:** {name}",
        "testset": "**بيانات الاختبار:** {test:,} رحلة (20% من {rows:,} صف بعد حذف المكرر)",
        "table": ["| الموديل | R² | متوسط الخطأ (₹) | جذر متوسط الخطأ (₹) |", "| --- | --- | --- | --- |"],
        "mean_row": "توقع متوسط السعر",
        "features": (
            "المدخلات: شركة الطيران، مدينة المغادرة والوصول، فترة المغادرة والوصول، عدد التوقفات، "
            "درجة السفر، مدة الرحلة، وعدد الأيام قبل السفر. رقم الصف وكود الرحلة غير مستخدمين."
        ),
        "insights_intro": (
            "اللي بتقوله البيانات، محسوب على {rows:,} رحلة بعد حذف المكرر. الرسومات كلها بتتقرأ من "
            "ملف تجميعات صغير جاهز، مش من ملف الداتا الكبير."
        ),
        "charts": {
            "price_dist": {
                "title": "توزيع الأسعار",
                "x": "السعر (₹)",
                "y": "عدد الرحلات",
                "takeaways": [
                    "{share_under_10k} من التذاكر أقل من ₹10,000، لكن المتوسط ({price_mean}) يقرب "
                    "من تلاتة أضعاف الوسيط ({price_median}).",
                    "الذيل طويل: أغلى 10% من التذاكر يبدأ من {price_p90}، وده اللي يخلي التوزيع "
                    "مائل ({price_skew}).",
                ],
            },
            "price_log": {
                "title": "نفس الأسعار على مقياس لوغاريتمي",
                "x": "لوغاريتم (1 + السعر)",
                "y": "عدد الرحلات",
                "takeaways": [
                    "أخذ اللوغاريتم يقرّب التوزيع من التماثل: معامل الالتواء ينزل من {price_skew} "
                    "لـ {price_log_skew}.",
                    "القمتين اللي في الرسم هما درجتي السفر: تجمع حوالي لوغاريتم {log_peak_low_log} "
                    "({log_peak_low_price}) وتاني حوالي {log_peak_high_log} ({log_peak_high_price}).",
                    "ده سبب شائع لاستخدام لوغاريتم السعر في الموديلات. الموديل الحالي بيتوقع السعر "
                    "مباشرة، و Gradient Boosting بيتعامل مع الالتواء كويس.",
                ],
            },
            "by_class": {
                "title": "متوسط السعر حسب درجة السفر",
                "x": "درجة السفر",
                "y": "متوسط السعر (₹)",
                "takeaways": [
                    "الأعمال متوسطها {business_mean} مقابل {economy_mean} في الاقتصادية، يعني "
                    "حوالي {class_ratio} أضعاف.",
                    "درجة السفر بتقسم البيانات لنظامين سعريين مختلفين، وهي أقوى مدخل في الموديل.",
                ],
            },
            "by_airline": {
                "title": "متوسط السعر حسب شركة الطيران",
                "x": "شركة الطيران",
                "y": "متوسط السعر (₹)",
                "takeaways": [
                    "المتوسط بيتراوح من {airline_low_mean} ({airline_low_name}) لـ "
                    "{airline_high_mean} ({airline_high_name})، فرق {airline_ratio} أضعاف.",
                    "أغلب الفرق سببه درجة السفر: {airline_high_share} من رحلات {airline_high_name} "
                    "درجة أعمال، بينما شركات الاقتصادي الأربعة مفيهاش أعمال خالص.",
                ],
            },
            "by_days": {
                "title": "متوسط السعر حسب الأيام قبل السفر",
                "x": "عدد الأيام قبل السفر",
                "y": "متوسط السعر (₹)",
                "takeaways": [
                    "أغلى متوسط سعر قبل السفر بـ {dearest_day} يوم ({dearest_mean})، وأرخصه حوالي "
                    "{cheapest_day} يوم ({cheapest_mean}).",
                    "الحجز قبل شهر متوسطه {day30_mean}، أقل بحوالي {saving_30} من الحجز قبل يومين.",
                    "الاتجاه حقيقي بس مش قوي: الارتباط {corr_days}.",
                ],
            },
            "by_duration": {
                "title": "متوسط السعر حسب مدة الرحلة",
                "x": "مدة الرحلة (ساعة)",
                "y": "متوسط السعر (₹)",
                "takeaways": [
                    "المتوسط بيطلع من {dur_low_mean} للرحلات أقل من 3 ساعات لـ {dur_peak_mean} عند "
                    "{dur_peak_band} ساعة، وبعدها يثبت.",
                    "المدة أقوى الأعمدة الرقمية، وبرضه ارتباطها لوحدها {corr_duration}.",
                ],
            },
            "stops_count": {
                "title": "عدد الرحلات حسب التوقفات",
                "x": "التوقفات",
                "y": "عدد الرحلات",
                "takeaways": [
                    "الرحلات بتوقف واحد {stops_one_share} من البيانات، وبدون توقف {stops_zero_share}، "
                    "وتقريبًا مفيش رحلات بتوقفين أو أكتر.",
                ],
            },
            "stops_mean": {
                "title": "متوسط السعر حسب التوقفات",
                "x": "التوقفات",
                "y": "متوسط السعر (₹)",
                "takeaways": [
                    "الرحلة بتوقف واحد متوسطها {stops_one_mean} مقابل {stops_zero_mean} لبدون توقف، "
                    "وده يبان غريب لحد ما تشوف درجة السفر.",
                    "{stops_one_business} من رحلات التوقف الواحد درجة أعمال، مقابل {stops_zero_business} "
                    "في الرحلات المباشرة. التوقفات بتوصف خط السير، مش سبب في السعر.",
                ],
            },
            "corr": {
                "title": "ارتباط الأعمدة الرقمية",
                "takeaways": [
                    "المدة هي العمود الرقمي الوحيد اللي ليه علاقة خطية واضحة بالسعر ({corr_duration})، "
                    "والأيام قبل السفر {corr_days}.",
                    "كلها علاقات ضعيفة، فالموديل محتاج الأعمدة الوصفية والتفاعلات بينها. عشان كده "
                    "Gradient Boosting بيكسب النموذج الخطي هنا.",
                ],
            },
        },
    },
}

# Display-only translations for categorical values. The values passed to the model
# stay exactly as they are in the dataset.
VALUE_LABELS = {
    "en": {
        "stops": {"zero": "non-stop", "one": "1 stop", "two_or_more": "2+ stops"},
    },
    "ar": {
        "class": {"Economy": "اقتصادية", "Business": "أعمال"},
        "stops": {"zero": "بدون توقف", "one": "توقف واحد", "two_or_more": "أكثر من توقف"},
        "departure_time": {
            "Early_Morning": "الصبح بدري",
            "Morning": "صباحًا",
            "Afternoon": "بعد الضهر",
            "Evening": "مساءً",
            "Night": "ليلًا",
            "Late_Night": "آخر الليل",
        },
        "arrival_time": {
            "Early_Morning": "الصبح بدري",
            "Morning": "صباحًا",
            "Afternoon": "بعد الضهر",
            "Evening": "مساءً",
            "Night": "ليلًا",
            "Late_Night": "آخر الليل",
        },
    },
}

MODEL_LABELS = {
    "ar": {
        "Ridge Regression": "انحدار ريدج",
        "Random Forest": "غابة عشوائية",
        "Gradient Boosting": "تعزيز التدرج",
    }
}

STOP_LABELS = {
    "en": {"zero": "non-stop", "one": "1 stop", "two_or_more": "2+ stops"},
    "ar": {"zero": "بدون توقف", "one": "توقف واحد", "two_or_more": "أكثر من توقف"},
}

BASE_CSS = """
<style>
  /* The default centred block is about 730px wide, which squeezes the paired charts.
     A wider block keeps the two-column layout readable on desktop; Streamlit still
     collapses to one column on a phone. */
  [data-testid="stMainBlockContainer"], .block-container { max-width: 1040px; }
</style>
"""

RTL_CSS = """
<style>
  [data-testid="stAppViewContainer"] { direction: rtl; }
  [data-testid="stAppViewContainer"] h1,
  [data-testid="stAppViewContainer"] h2,
  [data-testid="stAppViewContainer"] h3,
  [data-testid="stAppViewContainer"] h4,
  [data-testid="stAppViewContainer"] p,
  [data-testid="stAppViewContainer"] label,
  [data-testid="stAppViewContainer"] li { text-align: right; }
  [data-testid="stMetricValue"] { direction: ltr; unicode-bidi: isolate; text-align: right; }
  [data-testid="stExpander"] summary { direction: rtl; }
  [data-testid="stExpander"] table { direction: rtl; }
  [data-testid="stTabs"] [data-baseweb="tab-list"] { direction: rtl; }
</style>
"""


@st.cache_resource
def load_bundle(path: str) -> dict:
    return joblib.load(path)


@st.cache_data
def load_insights(path: str) -> dict:
    return json.loads(pathlib.Path(path).read_text())


def value_label(lang: str, column: str, value: str) -> str:
    return VALUE_LABELS.get(lang, {}).get(column, {}).get(value, value)


if not MODEL_PATH.exists():
    st.error(
        "Model artifact missing. Run `python train_model.py` to create "
        "models/flight_price_pipeline.joblib, then reload this page."
    )
    st.stop()

bundle = load_bundle(str(MODEL_PATH))
options = bundle["options"]
ranges = bundle["ranges"]
categorical = bundle["features"]["categorical"]
numeric = bundle["features"]["numeric"]
metrics = bundle["metrics"]

language = st.segmented_control(
    "Language / اللغة",
    ["English", "العربية"],
    default="English",
    label_visibility="collapsed",
    key="language",
)
lang = "ar" if language == "العربية" else "en"
t = TEXT[lang]

st.markdown(BASE_CSS, unsafe_allow_html=True)
if lang == "ar":
    st.markdown(RTL_CSS, unsafe_allow_html=True)


def default_index(column: str, preferred: str) -> int:
    values = options[column]
    return values.index(preferred) if preferred in values else 0


st.title(t["title"])
st.caption(
    t["caption"].format(
        rows=bundle["rows_after_dedupe"], r2=metrics["r2"], mae=metrics["mae"]
    )
)

tab_predict, tab_insights = st.tabs([t["tab_predict"], t["tab_insights"]])

with tab_predict:
    with st.form("flight_form"):
        left, right = st.columns(2)

        with left:
            airline = st.selectbox(
                t["airline"], options["airline"], index=default_index("airline", "Vistara")
            )
            source = st.selectbox(
                t["from"], options["source_city"], index=default_index("source_city", "Delhi")
            )
            departure_time = st.selectbox(
                t["departure_time"],
                options["departure_time"],
                index=default_index("departure_time", "Morning"),
                format_func=lambda value: value_label(lang, "departure_time", value),
            )
            stops = st.selectbox(
                t["stops"],
                options["stops"],
                index=default_index("stops", "zero"),
                format_func=lambda value: value_label(lang, "stops", value),
            )
            cabin = st.selectbox(
                t["class"],
                options["class"],
                index=default_index("class", "Economy"),
                format_func=lambda value: value_label(lang, "class", value),
            )

        with right:
            destination = st.selectbox(
                t["to"], options["destination_city"], index=default_index("destination_city", "Mumbai")
            )
            arrival_time = st.selectbox(
                t["arrival_time"],
                options["arrival_time"],
                index=default_index("arrival_time", "Night"),
                format_func=lambda value: value_label(lang, "arrival_time", value),
            )
            duration = st.number_input(
                t["duration"],
                min_value=round(ranges["duration"][0], 2),
                max_value=round(ranges["duration"][1], 2),
                value=2.25,
                step=0.25,
                help=t["duration_help"],
            )
            days_left = st.slider(
                t["days_left"],
                int(ranges["days_left"][0]),
                int(ranges["days_left"][1]),
                15,
                help=t["days_help"],
            )

        submitted = st.form_submit_button(t["predict"])

    if submitted:
        if source == destination:
            st.warning(t["same_city"])
        else:
            flight = pd.DataFrame(
                [
                    {
                        "airline": airline,
                        "source_city": source,
                        "departure_time": departure_time,
                        "stops": stops,
                        "arrival_time": arrival_time,
                        "destination_city": destination,
                        "class": cabin,
                        "duration": float(duration),
                        "days_left": int(days_left),
                    }
                ]
            )[categorical + numeric]

            predicted = float(bundle["pipeline"].predict(flight)[0])
            st.metric(t["fare"], f"₹{predicted:,.0f}")
            st.caption(
                t["result"].format(
                    airline=airline,
                    source=source,
                    destination=destination,
                    cabin=value_label(lang, "class", cabin),
                    stops=value_label(lang, "stops", stops),
                    duration=duration,
                    days=int(days_left),
                )
            )
            st.caption(t["disclaimer"])

    with st.expander(t["details"]):
        shipped = MODEL_LABELS.get(lang, {}).get(bundle["model_name"], bundle["model_name"])
        st.markdown(t["shipped"].format(name=shipped))
        st.markdown(
            t["testset"].format(test=bundle["rows_test"], rows=bundle["rows_after_dedupe"])
        )
        baseline = bundle["baseline"]
        baseline_r2 = 0.0 if abs(baseline["r2"]) < 0.0001 else baseline["r2"]
        table = list(t["table"])
        for name, scores in bundle["all_models"].items():
            shown = MODEL_LABELS.get(lang, {}).get(name, name)
            table.append(
                f"| {shown} | {scores['r2']:.4f} | {scores['mae']:,.0f} | {scores['rmse']:,.0f} |"
            )
        table.append(
            f"| {t['mean_row']} | {baseline_r2:.4f} | {baseline['mae']:,.0f} | {baseline['rmse']:,.0f} |"
        )
        st.markdown("\n".join(table))
        st.caption(t["features"])

with tab_insights:
    if not INSIGHTS_PATH.exists():
        st.info(
            "Insights not built yet. Run `python build_insights.py` to create models/insights.json."
        )
    else:
        insights = load_insights(str(INSIGHTS_PATH))

        by_class = {row["class"]: row for row in insights["class"]}
        airlines = insights["airline"]
        stops_rows = {row["stops"]: row for row in insights["stops"]}
        days = insights["days_left"]
        bands = insights["duration_bands"]
        corr_matrix = insights["correlation"]["matrix"]
        dearest = max(days, key=lambda row: row["mean"])
        cheapest = min(days, key=lambda row: row["mean"])
        day2 = next((row for row in days if row["days"] == 2), dearest)
        day30 = next((row for row in days if row["days"] == 30), cheapest)
        peak_band = max(bands, key=lambda row: row["mean"])

        log_bins = insights["price"]["log_bins"]
        low_peak = max((b for b in log_bins if (b["x0"] + b["x1"]) / 2 < 9.5), key=lambda b: b["count"])
        high_peak = max((b for b in log_bins if (b["x0"] + b["x1"]) / 2 >= 9.5), key=lambda b: b["count"])
        low_peak_log = (low_peak["x0"] + low_peak["x1"]) / 2
        high_peak_log = (high_peak["x0"] + high_peak["x1"]) / 2

        business = by_class.get("Business", {"mean": 0.0})
        economy = by_class.get("Economy", {"mean": 1.0})
        high, low = airlines[0], airlines[-1]

        fmt = {
            "rows": f"{insights['rows_used']:,}",
            "price_mean": iso(f"₹{insights['price']['mean']:,.0f}"),
            "price_median": iso(f"₹{insights['price']['median']:,.0f}"),
            "price_p90": iso(f"₹{insights['price']['p90']:,.0f}"),
            "price_skew": iso(f"{insights['price']['skew']:.2f}"),
            "price_log_skew": iso(f"{insights['price']['log_skew']:.2f}"),
            "log_peak_low_log": iso(f"{low_peak_log:.1f}"),
            "log_peak_low_price": iso(f"₹{math.expm1(low_peak_log):,.0f}"),
            "log_peak_high_log": iso(f"{high_peak_log:.1f}"),
            "log_peak_high_price": iso(f"₹{math.expm1(high_peak_log):,.0f}"),
            "share_under_10k": iso(f"{insights['price']['share_under_10000']:.0%}"),
            "business_mean": iso(f"₹{business['mean']:,.0f}"),
            "economy_mean": iso(f"₹{economy['mean']:,.0f}"),
            "class_ratio": iso(f"{business['mean'] / economy['mean']:.1f}"),
            "airline_high_name": high["airline"],
            "airline_high_mean": iso(f"₹{high['mean']:,.0f}"),
            "airline_high_share": iso(f"{high['business_share']:.0%}"),
            "airline_low_name": low["airline"],
            "airline_low_mean": iso(f"₹{low['mean']:,.0f}"),
            "airline_ratio": iso(f"{high['mean'] / low['mean']:.1f}"),
            "dearest_day": iso(str(dearest["days"])),
            "dearest_mean": iso(f"₹{dearest['mean']:,.0f}"),
            "cheapest_day": iso(str(cheapest["days"])),
            "cheapest_mean": iso(f"₹{cheapest['mean']:,.0f}"),
            "day30_mean": iso(f"₹{day30['mean']:,.0f}"),
            "saving_30": iso(f"₹{day2['mean'] - day30['mean']:,.0f}"),
            "corr_days": iso(f"{corr_matrix[1][2]:.2f}"),
            "corr_duration": iso(f"{corr_matrix[0][2]:.2f}"),
            "dur_low_mean": iso(f"₹{bands[0]['mean']:,.0f}"),
            "dur_peak_band": iso(peak_band["band"]),
            "dur_peak_mean": iso(f"₹{peak_band['mean']:,.0f}"),
            "stops_one_mean": iso(f"₹{stops_rows['one']['mean']:,.0f}"),
            "stops_zero_mean": iso(f"₹{stops_rows['zero']['mean']:,.0f}"),
            "stops_one_business": iso(f"{stops_rows['one']['business_share']:.0%}"),
            "stops_zero_business": iso(f"{stops_rows['zero']['business_share']:.0%}"),
            "stops_one_share": iso(f"{stops_rows['one']['count'] / insights['rows_used']:.0%}"),
            "stops_zero_share": iso(f"{stops_rows['zero']['count'] / insights['rows_used']:.0%}"),
        }

        st.caption(t["insights_intro"].format(rows=insights["rows_used"]))

        def takeaways(key: str) -> None:
            for line in t["charts"][key]["takeaways"]:
                st.markdown(f"- {line.format(**fmt)}")

        def section(key: str) -> None:
            st.markdown(f"#### {t['charts'][key]['title']}")

        # 1. Price distribution and its log view
        col_a, col_b = st.columns(2)
        with col_a:
            section("price_dist")
            hist = pd.DataFrame(insights["price"]["bins"])
            chart = (
                alt.Chart(hist)
                .mark_rect(color="#4c72b0")
                .encode(
                    x=alt.X("x0:Q", title=t["charts"]["price_dist"]["x"], axis=alt.Axis(format="~s")),
                    x2=alt.X2("x1:Q"),
                    y=alt.Y("count:Q", title=t["charts"]["price_dist"]["y"]),
                    y2=alt.Y2(datum=0),
                    tooltip=[
                        alt.Tooltip("x0:Q", title="from", format=",.0f"),
                        alt.Tooltip("x1:Q", title="to", format=",.0f"),
                        alt.Tooltip("count:Q", title="flights", format=","),
                    ],
                )
                .properties(height=220)
            )
            st.altair_chart(chart.properties(width="container"), width="stretch")
            takeaways("price_dist")

        with col_b:
            section("price_log")
            log_hist = pd.DataFrame(insights["price"]["log_bins"])
            log_chart = (
                alt.Chart(log_hist)
                .mark_rect(color="#55a868")
                .encode(
                    x=alt.X("x0:Q", title=t["charts"]["price_log"]["x"]),
                    x2=alt.X2("x1:Q"),
                    y=alt.Y("count:Q", title=t["charts"]["price_log"]["y"]),
                    y2=alt.Y2(datum=0),
                    tooltip=[
                        alt.Tooltip("x0:Q", title="log1p from", format=".2f"),
                        alt.Tooltip("x1:Q", title="log1p to", format=".2f"),
                        alt.Tooltip("count:Q", title="flights", format=","),
                    ],
                )
                .properties(height=220)
            )
            st.altair_chart(log_chart.properties(width="container"), width="stretch")
            takeaways("price_log")

        # 2. Cabin class and airline
        col_a, col_b = st.columns(2)
        with col_a:
            section("by_class")
            class_df = pd.DataFrame(insights["class"])
            class_df["label"] = class_df["class"].map(lambda v: value_label(lang, "class", v))
            class_chart = (
                alt.Chart(class_df)
                .mark_bar()
                .encode(
                    x=alt.X("label:N", title=t["charts"]["by_class"]["x"], sort=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("mean:Q", title=t["charts"]["by_class"]["y"], axis=alt.Axis(format="~s")),
                    color=alt.Color("label:N", legend=None),
                    tooltip=[
                        alt.Tooltip("label:N", title="class"),
                        alt.Tooltip("mean:Q", title="mean ₹", format=",.0f"),
                        alt.Tooltip("median:Q", title="median ₹", format=",.0f"),
                        alt.Tooltip("count:Q", title="flights", format=","),
                    ],
                )
                .properties(height=220)
            )
            labels = (
                alt.Chart(class_df)
                .mark_text(dy=-8, fontSize=11)
                .encode(
                    x=alt.X("label:N", sort=None),
                    y=alt.Y("mean:Q"),
                    text=alt.Text("mean:Q", format=",.0f"),
                )
            )
            st.altair_chart((class_chart + labels).properties(width="container"), width="stretch")
            takeaways("by_class")

        with col_b:
            section("by_airline")
            airline_df = pd.DataFrame(insights["airline"])
            airline_chart = (
                alt.Chart(airline_df)
                .mark_bar(color="#8172b2")
                .encode(
                    x=alt.X("airline:N", title=t["charts"]["by_airline"]["x"], sort="-y", axis=alt.Axis(labelAngle=-30)),
                    y=alt.Y("mean:Q", title=t["charts"]["by_airline"]["y"], axis=alt.Axis(format="~s")),
                    tooltip=[
                        alt.Tooltip("airline:N", title="airline"),
                        alt.Tooltip("mean:Q", title="mean ₹", format=",.0f"),
                        alt.Tooltip("median:Q", title="median ₹", format=",.0f"),
                        alt.Tooltip("business_share:Q", title="business share", format=".0%"),
                        alt.Tooltip("count:Q", title="flights", format=","),
                    ],
                )
                .properties(height=220)
            )
            st.altair_chart(airline_chart.properties(width="container"), width="stretch")
            takeaways("by_airline")

        # 3. Days before departure
        section("by_days")
        days_df = pd.DataFrame(days)
        days_chart = (
            alt.Chart(days_df)
            .mark_line(point=alt.OverlayMarkDef(size=25), color="#c44e52")
            .encode(
                x=alt.X("days:Q", title=t["charts"]["by_days"]["x"]),
                y=alt.Y("mean:Q", title=t["charts"]["by_days"]["y"], scale=alt.Scale(zero=False), axis=alt.Axis(format="~s")),
                tooltip=[
                    alt.Tooltip("days:Q", title="days left"),
                    alt.Tooltip("mean:Q", title="mean ₹", format=",.0f"),
                    alt.Tooltip("count:Q", title="flights", format=","),
                ],
            )
            .properties(height=240)
        )
        st.altair_chart(days_chart.properties(width="container"), width="stretch")
        takeaways("by_days")

        # 4. Duration and the correlation matrix
        col_a, col_b = st.columns(2)
        with col_a:
            section("by_duration")
            bands_df = pd.DataFrame(bands)
            duration_chart = (
                alt.Chart(bands_df)
                .mark_bar(color="#4c72b0")
                .encode(
                    x=alt.X("band:N", title=t["charts"]["by_duration"]["x"], sort=[row["band"] for row in bands]),
                    y=alt.Y("mean:Q", title=t["charts"]["by_duration"]["y"], axis=alt.Axis(format="~s")),
                    tooltip=[
                        alt.Tooltip("band:N", title="hours"),
                        alt.Tooltip("mean:Q", title="mean ₹", format=",.0f"),
                        alt.Tooltip("count:Q", title="flights", format=","),
                    ],
                )
                .properties(height=220)
            )
            st.altair_chart(duration_chart.properties(width="container"), width="stretch")
            takeaways("by_duration")

        with col_b:
            section("corr")
            labels = insights["correlation"]["labels"]
            corr_rows = [
                {"row": labels[i], "col": labels[j], "value": corr_matrix[i][j]}
                for i in range(len(labels))
                for j in range(len(labels))
            ]
            corr_df = pd.DataFrame(corr_rows)
            base = alt.Chart(corr_df).encode(
                x=alt.X("col:N", title=None, sort=labels),
                y=alt.Y("row:N", title=None, sort=labels),
            )
            heat = base.mark_rect().encode(
                color=alt.Color(
                    "value:Q",
                    scale=alt.Scale(scheme="redblue", domain=[-1, 1]),
                    legend=alt.Legend(title=None, orient="right"),
                ),
                tooltip=[
                    alt.Tooltip("row:N", title="row"),
                    alt.Tooltip("col:N", title="column"),
                    alt.Tooltip("value:Q", title="r", format=".2f"),
                ],
            )
            text = base.mark_text(fontSize=11).encode(
                text=alt.Text("value:Q", format=".2f"),
                color=alt.condition(
                    "abs(datum.value) > 0.6", alt.value("white"), alt.value("#222222")
                ),
            )
            st.altair_chart((heat + text).properties(height=220, width="container"), width="stretch")
            takeaways("corr")

        # 5. Stops: how many, and what they cost
        col_a, col_b = st.columns(2)
        with col_a:
            section("stops_count")
            stops_df = pd.DataFrame(insights["stops"])
            stops_df["label"] = stops_df["stops"].map(lambda v: STOP_LABELS[lang].get(v, v))
            stops_df = stops_df.set_index("stops").loc[
                [s for s in ["zero", "one", "two_or_more"] if s in stops_df["stops"].values]
            ].reset_index()
            count_chart = (
                alt.Chart(stops_df)
                .mark_bar(color="#937860")
                .encode(
                    x=alt.X("label:N", title=t["charts"]["stops_count"]["x"], sort=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("count:Q", title=t["charts"]["stops_count"]["y"], axis=alt.Axis(format="~s")),
                    tooltip=[
                        alt.Tooltip("label:N", title="stops"),
                        alt.Tooltip("count:Q", title="flights", format=","),
                    ],
                )
                .properties(height=200)
            )
            st.altair_chart(count_chart.properties(width="container"), width="stretch")
            takeaways("stops_count")

        with col_b:
            section("stops_mean")
            mean_chart = (
                alt.Chart(stops_df)
                .mark_bar(color="#64b5cd")
                .encode(
                    x=alt.X("label:N", title=t["charts"]["stops_mean"]["x"], sort=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("mean:Q", title=t["charts"]["stops_mean"]["y"], axis=alt.Axis(format="~s")),
                    tooltip=[
                        alt.Tooltip("label:N", title="stops"),
                        alt.Tooltip("mean:Q", title="mean ₹", format=",.0f"),
                        alt.Tooltip("business_share:Q", title="business share", format=".0%"),
                    ],
                )
                .properties(height=200)
            )
            st.altair_chart(mean_chart.properties(width="container"), width="stretch")
            takeaways("stops_mean")
