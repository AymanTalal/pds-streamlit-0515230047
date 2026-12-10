# 🚌 İstanbul Public Transport Crowd Predictor

**Will a bus, metro, tram or ferry line be 🟢 Quiet, 🟡 Normal or 🔴 Crowded on a given day and hour?**

[![Open the app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://istanbul-transit-crowd.streamlit.app/)

**Live app:** https://istanbul-transit-crowd.streamlit.app/

| | |
|---|---|
| **Author** | Ayman Ramadan |
| **Course** | Programming for Data Science (YBSB3003), Term Project |
| **University** | İstanbul University, Faculty of Economics, Management Information Systems |

---

## 1. Problem & motivation
İstanbul's public transport carries millions of trips every day. Knowing **when and where a
line will be crowded** helps:
- **İBB / İETT / Metro İstanbul** plan extra vehicles and staff at the right hours,
- **passengers** choose a quieter time or line and travel more comfortably,
- the city use its transport capacity better (sustainability, smart mobility).

This project turns İBB's open transport data into a **classification model** that predicts the
crowd level of a line from the **line**, the **day** and the **hour**.

## 2. Dataset
| | |
|---|---|
| **Name** | Hourly Public Transport Data Set (Saatlik Toplu Ulaşım Veri Seti) |
| **Owner / publisher** | BELBİM A.Ş., İstanbul Metropolitan Municipality (İBB) Open Data Portal |
| **Source** | https://data.ibb.gov.tr/dataset/hourly-public-transport-data-set |
| **File used** | `hourly_transportation_202311.csv`: November 2023, ~16 million rows, 1.6 GB |
| **License** | see the dataset page on the İBB Open Data Portal |

The original file is too large for GitHub, so it is **not** included. `prepare_data.py`
summarises it into **`data/ibb_crowd.csv` (33,144 rows)**: boardings are added up per
**line, date and hour**, and the **50 busiest lines** plus four bus lines to Vezneciler /
İstanbul University (36V, 38B, 50V, 86V) are kept. The data contains **no personal information**.

**One row = one line, on one day, at one hour.**

| Column | Role | Description |
|---|---|---|
| `line_name` | predictor | line code (e.g. M2, 34, MARMARAY, 38B) |
| `road_type` | predictor | OTOYOL (road), RAYLI (rail), DENİZ (sea) |
| `day_of_week` | predictor | Monday … Sunday |
| `is_weekend` | predictor | Yes / No |
| `hour` | predictor | 0 – 23 |
| `total_boardings` | used only to create the target | boardings in that hour |
| `crowd_level` | **target** | 🟢 Quiet (< 700) · 🟡 Normal (700–2,000) · 🔴 Crowded (> 2,000) |

## 3. What the app contains
| Tab | Content |
|---|---|
| 📋 **Data Overview** | problem and relevance, source, preview, data types, `describe()`, target vs. predictors, class distribution |
| 📊 **Visualization** | histogram, box plot and scatter plot, each with an explanation |
| 🧹 **Pre-processing** | missing value check, discretization of the target, one-hot encoding, scale check |
| ⭐ **Feature Importance** | Random Forest importances on the training set, ranking, interpretation, feature selection check |
| 🤖 **Model** | stratified 80/20 split, leakage-free Pipeline, Random Forest, accuracy, error rate, confusion matrix |
| 🔮 **Prediction** | choose a line, day and hour, get the predicted crowd level and class probabilities |

## 4. Method
- **Pre-processing:** no missing values in the prepared data; the `town` column of the original
  file was not used because it is unreliable for bus lines. The target is created by
  **discretization** with fixed limits. Categorical predictors are **one-hot encoded**.
  **No normalization:** Random Forest is not sensitive to the scale of the variables.
- **No data leakage:** `OneHotEncoder` and the model are in one scikit-learn **Pipeline** that is
  fitted on the **training set only**; the test set and the user's input use the same fitted Pipeline.
  `total_boardings` is never used as a predictor, because the target is made from it.
- **Model:** `RandomForestClassifier(n_estimators=100, random_state=42)`, chosen because most
  predictors are categorical and it does not need scaling.

## 5. Results (test set, 20%)
| Metric | Value |
|---|---|
| Accuracy | **≈ 91.5%** |
| Error rate | **≈ 8.5%** |
| Most important predictor | `hour`, followed by `line_name` and `road_type` |

Most errors happen between neighbouring classes (Quiet ↔ Normal, Normal ↔ Crowded).

**Limitation:** the crowd level is based on the **number of boardings**, not on vehicle size, so
bus lines are more often Quiet or Normal than metro lines, even when a bus feels full.

## 6. Project structure
```
├── app.py                  # Streamlit application
├── prepare_data.py         # builds data/ibb_crowd.csv from the original İBB file
├── data/
│   └── ibb_crowd.csv       # prepared dataset
├── requirements.txt        # required packages
├── .streamlit/config.toml  # app theme
└── README.md
```

## 7. Run locally
```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
To rebuild the dataset: download the November 2023 file from the source link into `data/raw/`
and run `python prepare_data.py`.

## 8. References
- İBB Open Data Portal, Hourly Public Transport Data Set: https://data.ibb.gov.tr/dataset/hourly-public-transport-data-set
- Streamlit documentation: https://docs.streamlit.io
- scikit-learn documentation (Pipeline, ColumnTransformer, OneHotEncoder, RandomForestClassifier, metrics): https://scikit-learn.org/stable/
- pandas documentation: https://pandas.pydata.org/docs/
- Seaborn / Matplotlib documentation: https://seaborn.pydata.org · https://matplotlib.org
- Course materials: Programming for Data Science, Assoc. Prof. Elif Kartal, İstanbul University
  (data pre-processing, data leakage, feature selection, Streamlit).

## 9. AI Use Statement
I used **Claude (Anthropic)** as an assistant in this project:
- to help choose and check the dataset and the classification target,
- to help write `prepare_data.py`, the code of `app.py` (all six tabs and the design) and this README,
- to explain the code, the charts and the results step by step and connect each step to the course topics.

**How I checked the output:** I ran the app locally and online and checked every tab, compared the
methods with the course materials (data leakage, pre-processing, feature selection, Random Forest),
and went through the code to understand what each part does. All results shown in the app are the
real results obtained on the data.
