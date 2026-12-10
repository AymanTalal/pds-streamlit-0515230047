# İstanbul Public Transport Crowd Predictor

**Student:** Ayman ___SURNAME___ · **Student number:** ___NUMBER___
**Course:** Programming for Data Science (YBSB3003) · Term Project · İstanbul University, MIS
**App link:** ___https://....streamlit.app___

## Project
An interactive Streamlit app that predicts whether an İstanbul public transport line
(bus, metro, tram, Marmaray or ferry) will be **Quiet**, **Normal** or **Crowded** on a
given **day of the week** and **hour**. The app walks through the full workflow:
data overview, visualization, pre-processing, feature importance, a Random Forest
classification model and a prediction interface.

**Why it matters:** knowing when and where lines are crowded helps İBB / İETT / Metro
İstanbul plan vehicles and staff, and helps passengers travel at quieter times.

## Dataset
- **Name:** Hourly Public Transport Data Set (Saatlik Toplu Ulaşım Veri Seti)
- **Owner / publisher:** BELBİM A.Ş., İstanbul Metropolitan Municipality (İBB) Open Data Portal
- **Source:** https://data.ibb.gov.tr/dataset/hourly-public-transport-data-set
- **File used:** `hourly_transportation_202311.csv` (November 2023, ~16 million rows, 1.6 GB)
- **License:** see the dataset page on the İBB Open Data Portal.

The original file is too large for GitHub, so it is **not** in this repository.
`prepare_data.py` summarises it into `data/ibb_crowd.csv` (33,144 rows):
boardings are added up per **line, date and hour**, and the **50 busiest lines** plus four bus lines to Vezneciler / İstanbul University (36V, 38B, 50V, 86V) are kept.
The data contains no personal information.

| Column | Role | Description |
|---|---|---|
| `line_name` | predictor | line code (e.g. M2, 34, MARMARAY) |
| `road_type` | predictor | OTOYOL (road), RAYLI (rail), DENİZ (sea) |
| `day_of_week` | predictor | Monday … Sunday |
| `is_weekend` | predictor | Yes / No |
| `hour` | predictor | 0 – 23 |
| `total_boardings` | used only to create the target | boardings in that hour |
| `crowd_level` | **target** | Quiet (< 700), Normal (700–2,000), Crowded (> 2,000) |

## Method (short)
- Pre-processing: missing value check (the unreliable `town` column was not used), discretization of the target (fixed bins),
  one-hot encoding; no normalization (Random Forest is not scale-sensitive).
- Feature importance: Random Forest `feature_importances_` on the training set.
- Model: `RandomForestClassifier(n_estimators=100, random_state=42)` in a scikit-learn
  `Pipeline` with `OneHotEncoder`, 80/20 stratified train/test split (no data leakage).
- Result on the test set: **accuracy ≈ 91.5%, error rate ≈ 8.5%**.

## How to run locally
```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
To rebuild `data/ibb_crowd.csv`, download the November 2023 file from the source link into
`data/raw/` and run `python prepare_data.py`.

## Files
- `app.py` – the Streamlit application
- `prepare_data.py` – turns the original İBB file into the small dataset
- `data/ibb_crowd.csv` – the prepared dataset
- `requirements.txt` – required packages

## References
- İBB Open Data Portal – Hourly Public Transport Data Set: https://data.ibb.gov.tr/dataset/hourly-public-transport-data-set
- Streamlit documentation: https://docs.streamlit.io
- scikit-learn documentation (Pipeline, ColumnTransformer, OneHotEncoder, RandomForestClassifier): https://scikit-learn.org/stable/
- pandas documentation: https://pandas.pydata.org/docs/
- Course materials: Programming for Data Science, Assoc. Prof. Elif Kartal, İstanbul University
  (data pre-processing, data leakage, feature selection, Streamlit).

## AI Use Statement
I used **Claude (Anthropic)** as an assistant in this project:
- to help choose and check the dataset and the classification target,
- to help write `prepare_data.py` and the code of `app.py` (all six tabs) and this README,
- to explain the code, the charts and the results step by step, and to connect each step
  to the course topics.

**How I checked the output:** I ran the app locally and checked every tab, compared the
results with the course materials (data leakage, pre-processing, feature selection,
Random Forest), and went through the code to understand what each part does.
All results shown in the app are the real results obtained on the data.
