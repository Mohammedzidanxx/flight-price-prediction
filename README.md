# ✈️ Flight Price Prediction

A regression project that predicts Indian domestic airfare from the properties of a trip:
airline, route, cabin class, departure and arrival time band, number of stops, flight
duration and how many days before departure the ticket is booked.

**Live demo:** https://mz-flight-price.streamlit.app/

The app switches between English and Arabic (right to left) from the control at the top. City and airline names stay as they appear in the dataset.

---

## 📊 Dataset

`airlines_flights_data.csv` — 300,153 rows of Indian domestic flights with 11 columns:

| Column | Meaning |
| --- | --- |
| `airline` | Carrier (AirAsia, Air_India, GO_FIRST, Indigo, SpiceJet, Vistara) |
| `flight` | Flight code, e.g. `SG-8709` |
| `source_city`, `destination_city` | Six metros |
| `departure_time`, `arrival_time` | Time band (Early_Morning … Late_Night) |
| `stops` | `zero`, `one`, `two_or_more` |
| `class` | Economy or Business |
| `duration` | Total flight time in hours |
| `days_left` | Days between booking and departure |
| `price` | Ticket price in INR (target) |

`index` is a row id and `flight` is an identifier of a specific service, not a property of
a trip, so both are dropped before training. Keeping the flight code would let the model
memorise routes instead of learning from airline, route, class, duration and timing.

---

## 🧹 Method

1. Drop `index` and `flight`, drop rows with a missing target.
2. Remove 2,213 duplicate rows (identical on the ten remaining columns; the raw file has no
   full-row duplicates because `index` is unique). Otherwise the same flight would appear in both
   train and test and inflate the score. **297,940 rows remain.**
3. 80/20 train–test split (`random_state=42`): 238,352 train, 59,588 test.
4. Preprocess inside a scikit-learn `Pipeline`: one-hot encoding for the seven categorical
   columns, standard scaling for `duration` and `days_left`. Because preprocessing lives
   inside the pipeline, the app cannot encode an input differently from training.
5. Compare three models, then ship the best one that is small enough to deploy.

---

## 📈 Results (held-out 20% test set)

| Model | R² | MAE (₹) | RMSE (₹) | Artifact size |
| --- | --- | --- | --- | --- |
| Ridge Regression | 0.9109 | 4,577 | 6,766 | < 0.1 MB |
| Random Forest (60 trees) | 0.9862 | 1,085 | 2,659 | 350 MB |
| **Gradient Boosting (shipped)** | **0.9864** | **1,412** | **2,642** | **13 MB** |
| Predicting the mean fare | 0.0000 | 19,780 | 22,664 | — |

The mean-predictor row is the floor: every model has to beat it clearly, and it shows how
much of the fare is explained by trip properties alone.

Gradient Boosting is shipped because it matches Random Forest on R², has the lowest RMSE,
and serialises to 13 MB. The Random Forest scored marginally better on MAE but its artifact
is 350 MB, which cannot be pushed to GitHub (100 MB file limit) or loaded comfortably on
Streamlit Community Cloud.

R² is high because this dataset's fare is largely a function of cabin class, airline, route,
duration and days before departure. No price-derived column is used as an input.

---

## 🔧 History: the first version, replaced on 15 December 2026

This section is a record of what the project used to be, not a description of the current code.
The first version had three defects, all fixed in the rewrite that this repository now holds:

- Its saved `gbr_reg.pkl` had been trained on 11 inputs that included `price_log` and
  `duration_log`. `price_log` is the log of the target, so that model was partly predicting price
  from price. Those columns were never created in the old `airline.ipynb`, so the artifact and the
  notebook had drifted apart. `airline.ipynb` was regenerated from the current pipeline and now
  runs end to end on the real dataset.
- The old notebook overwrote `df['airline'] = le.fit_transform(df['flight'])`, replacing the
  carrier with flight codes, and left `flight` itself in `X`.
- The old app collected 11 unrelated numbers (`source`, `destination`, `total_stops`, `day`,
  `month`, `dep_hour`, `arr_hour`, `price_per_km`, `distance`) that the model had never seen, so
  even a successful prediction would have been meaningless.

Nothing above is in the current code: one artifact holds the whole pipeline, and the app builds
exactly the DataFrame the model was trained on.

---

## 🗂️ Project structure

```
app.py                          Streamlit app (Predict and Insights tabs)
train_model.py                  training script (writes models/ and metrics.json)
build_insights.py               writes models/insights.json, the aggregates behind the Insights tab
airline.ipynb                   the same pipeline as an executed notebook, with EDA
metrics.json                    scores, feature list, versions from the last training run
models/flight_price_pipeline.joblib   preprocessing + model, 13 MB
models/insights.json            precomputed EDA aggregates, 11 KB
airlines_flights_data.csv       dataset
requirements.txt                pinned dependencies
```

`gbr_reg.pkl` and `xgb_reg.pkl` from the first version are no longer used and can be deleted.

---

## 📊 The Insights tab

The second tab turns the notebook's exploratory analysis into eight charts with short written
takeaways, in English and in Arabic:

1. Price distribution, and the same prices on a log scale.
2. Mean price by cabin class.
3. Mean price by airline, with the cabin mix that explains most of the gap.
4. Mean price by days before departure.
5. Mean price by flight duration.
6. Flights by number of stops, and mean price by number of stops.
7. Correlation of the three numeric columns.

The 24 MB CSV is not read at runtime. `build_insights.py` reduces it to `models/insights.json`
(11 KB of histograms, group means and a correlation matrix), and the app draws from that, so the
tab costs the same whether the app has one visitor or a hundred.

---

## ▶️ Run locally

```bash
pip install -r requirements.txt
python train_model.py      # optional: rebuilds models/flight_price_pipeline.joblib (~90 s)
python build_insights.py   # optional: rebuilds models/insights.json (~5 s)
streamlit run app.py
```

The app reads `models/flight_price_pipeline.joblib`, so it works without re-training.

---

## ⚠️ Limitations

- Indian domestic routes only, and fares are in INR.
- The data has no travel date, season or holiday signal, and no booking-date feature beyond
  `days_left`.
- The model estimates from historical fares. It is not a live fare quote, and it cannot know
  about sales or seat availability.
- Inputs far outside the observed ranges (for example a very short duration with two stops)
  produce less reliable estimates, because few such flights exist in the data.
