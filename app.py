"""Streamlit app for the Flight Price Prediction model (English / Arabic)."""

import pathlib

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = pathlib.Path(__file__).parent / "models" / "flight_price_pipeline.joblib"

st.set_page_config(
    page_title="Flight Price Prediction | توقع أسعار الطيران",
    page_icon="✈️",
    layout="centered",
)

TEXT = {
    "en": {
        "title": "✈️ Flight Price Prediction",
        "caption": (
            "Fare estimate for Indian domestic flights, trained on {rows:,} historical "
            "flights. Held-out test R² {r2:.3f}, mean absolute error ₹{mae:,.0f}."
        ),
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
    },
    "ar": {
        "title": "✈️ توقع أسعار تذاكر الطيران",
        "caption": (
            "تقدير سعر التذكرة على الرحلات الداخلية في الهند، الموديل متدرّب على {rows:,} رحلة. "
            "على بيانات الاختبار \u2066R² {r2:.3f}\u2069 ومتوسط الخطأ \u2066₹{mae:,.0f}\u2069"
        ),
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
    }
}

MODEL_LABELS = {
    "ar": {
        "Ridge Regression": "انحدار ريدج",
        "Random Forest": "غابة عشوائية",
        "Gradient Boosting": "تعزيز التدرج",
    }
}

RTL_CSS = """
<style>
  [data-testid="stAppViewContainer"] { direction: rtl; }
  [data-testid="stAppViewContainer"] h1,
  [data-testid="stAppViewContainer"] h2,
  [data-testid="stAppViewContainer"] h3,
  [data-testid="stAppViewContainer"] p,
  [data-testid="stAppViewContainer"] label,
  [data-testid="stAppViewContainer"] li { text-align: right; }
  [data-testid="stMetricValue"] { direction: ltr; unicode-bidi: isolate; text-align: right; }
  [data-testid="stExpander"] summary { direction: rtl; }
  [data-testid="stExpander"] table { direction: rtl; }
</style>
"""


@st.cache_resource
def load_bundle(path: str) -> dict:
    return joblib.load(path)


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

if lang == "ar":
    st.markdown(RTL_CSS, unsafe_allow_html=True)


def value_label(column: str, value: str) -> str:
    return VALUE_LABELS.get(lang, {}).get(column, {}).get(value, value)


def default_index(column: str, preferred: str) -> int:
    values = options[column]
    return values.index(preferred) if preferred in values else 0


st.title(t["title"])
st.caption(
    t["caption"].format(
        rows=bundle["rows_after_dedupe"], r2=metrics["r2"], mae=metrics["mae"]
    )
)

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
            format_func=lambda value: value_label("departure_time", value),
        )
        stops = st.selectbox(
            t["stops"],
            options["stops"],
            index=default_index("stops", "zero"),
            format_func=lambda value: value_label("stops", value),
        )
        cabin = st.selectbox(
            t["class"],
            options["class"],
            index=default_index("class", "Economy"),
            format_func=lambda value: value_label("class", value),
        )

    with right:
        destination = st.selectbox(
            t["to"], options["destination_city"], index=default_index("destination_city", "Mumbai")
        )
        arrival_time = st.selectbox(
            t["arrival_time"],
            options["arrival_time"],
            index=default_index("arrival_time", "Night"),
            format_func=lambda value: value_label("arrival_time", value),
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
                cabin=value_label("class", cabin),
                stops=value_label("stops", stops),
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
