# app.py - İstanbul Public Transport Crowd Predictor
# Programming for Data Science - Term Project (Streamlit)
import os
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Page settings (must be the first Streamlit command)
st.set_page_config(page_title="İstanbul Transit Crowd Predictor",
                   page_icon="🚌", layout="wide")
sns.set_theme(style="whitegrid")   # one clean style for all charts

# One colour scheme for the whole app
PRIMARY = "#0F6E8C"
CROWD_COLORS = {"Quiet": "#2E9E6A", "Normal": "#E8B830", "Crowded": "#D9534F"}
ICONS = {"Quiet": "🟢", "Normal": "🟡", "Crowded": "🔴"}

# Small CSS for a cleaner look (banner, cards, tabs)
st.markdown("""
<style>
.hero {background: linear-gradient(120deg, #0F6E8C 0%, #12436B 100%);
       color: white; padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1rem;}
.hero h1 {color: white; margin: 0; font-size: 2.1rem;}
.hero p {color: #DCEFF5; margin: .4rem 0 0 0; font-size: 1.05rem;}
div[data-testid="stMetric"] {background: #F1F6F8; border: 1px solid #DCE8ED;
       border-radius: 12px; padding: .8rem 1rem;}
.stTabs [data-baseweb="tab-list"] {gap: .4rem;}
.stTabs [data-baseweb="tab"] {background: #F1F6F8; border-radius: 10px 10px 0 0;
       padding: .5rem 1rem; font-weight: 600;}
.stTabs [aria-selected="true"] {background: #0F6E8C; color: white !important;}
.result-card {padding: 1.2rem 1.5rem; border-radius: 14px; color: white;
       font-size: 1.5rem; font-weight: 700; margin: .5rem 0;}
.result-card span {display: block; font-size: 1rem; font-weight: 400; opacity: .9;}
</style>
""", unsafe_allow_html=True)


# Load the data only once and keep it in memory (cache) -> the app stays fast
DATA_FILE = "data/ibb_crowd.csv"


@st.cache_data
def load_data(file_version):
    # file_version = time the file was last changed -> a new file is loaded automatically
    data = pd.read_csv(DATA_FILE, dtype={"line_name": str})
    # Create the TARGET from total_boardings with fixed, domain-based limits
    # (fixed limits do not learn anything from the data -> no leakage)
    data["crowd_level"] = pd.cut(data["total_boardings"],
                                 bins=[0, 700, 2000, float("inf")],
                                 labels=["Quiet", "Normal", "Crowded"],
                                 right=False)
    data["crowd_level"] = data["crowd_level"].astype(str)
    return data


TARGET = "crowd_level"
PREDICTORS = ["line_name", "road_type", "day_of_week", "is_weekend", "hour"]
CLASS_ORDER = ["Quiet", "Normal", "Crowded"]
CATEGORICAL = ["line_name", "road_type", "day_of_week", "is_weekend"]
NUMERIC = ["hour"]


# ---------- Modelling helpers (used in Tabs 4, 5 and 6) ----------
@st.cache_data
def split_data(data):
    """80% training / 20% test, same class shares in both (stratify), fixed random_state."""
    X = data[PREDICTORS]
    y = data[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def make_pipeline(categorical):
    """Pre-processing + model in ONE Pipeline -> everything is fitted on the training set only."""
    preprocess = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), categorical)],
        remainder="passthrough")          # 'hour' goes in unchanged (no scaling needed for RF)
    return Pipeline([
        ("preprocess", preprocess),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
    ])


@st.cache_resource
def train_model(X_train, y_train, features):
    categorical = [f for f in features if f in CATEGORICAL]
    model = make_pipeline(categorical)
    model.fit(X_train[features], y_train)
    return model


df = load_data(os.path.getmtime(DATA_FILE))

st.markdown("""
<div class="hero">
  <h1>🚌 İstanbul Public Transport Crowd Predictor</h1>
  <p>Will a bus, metro, tram or ferry line be 🟢 Quiet, 🟡 Normal or 🔴 Crowded
  on a given day and hour? · A machine-learning app built on İBB open data</p>
</div>
""", unsafe_allow_html=True)

# Train the model once (cached) so its results can be shown in the sidebar on every tab
X_train, X_test, y_train, y_test = split_data(df)
model = train_model(X_train, y_train, PREDICTORS)
y_pred = model.predict(X_test[PREDICTORS])
accuracy = accuracy_score(y_test, y_pred)
error_rate = 1 - accuracy

# Key numbers at the top of the page
k1, k2, k3, k4 = st.columns(4)
k1.metric("Lines analysed", df["line_name"].nunique())
k2.metric("Line-hours (rows)", f"{len(df):,}")
k3.metric("Period", "Nov 2023")
k4.metric("Model accuracy", f"{accuracy*100:.1f}%")
st.divider()

# ---------- Sidebar (visible on every tab) ----------
with st.sidebar:
    st.title("🚌 Transit Crowd Predictor")
    st.caption("Predicting crowding on İstanbul public transport")

    st.header("📊 Model performance")
    st.markdown("**Random Forest** (100 trees), evaluated on the **test set** (20%)")
    m1, m2 = st.columns(2)
    m1.metric("Accuracy", f"{accuracy*100:.1f}%")
    m2.metric("Error rate", f"{error_rate*100:.1f}%")
    st.caption(f"Training rows: {len(X_train):,} · Test rows: {len(X_test):,}")

    st.header("🚦 Crowd levels")
    st.markdown("🟢 **Quiet**: fewer than 700 boardings / hour  \n"
                "🟡 **Normal**: 700 – 2,000 boardings / hour  \n"
                "🔴 **Crowded**: more than 2,000 boardings / hour")

    st.header("🧭 How to use")
    st.markdown("1. **Data Overview**: the problem and the data  \n"
                "2. **Visualization**: patterns in the data  \n"
                "3. **Pre-processing**: preparing the data  \n"
                "4. **Feature Importance**: what matters most  \n"
                "5. **Model**: training and results  \n"
                "6. **Prediction**: try it yourself!")

    st.header("ℹ️ About")
    st.markdown("**Author:** Ayman Ramadan  \n"
                "**Course:** Programming for Data Science (YBSB3003)  \n"
                "**University:** İstanbul University, MIS  \n"
                "**Data:** [İBB Open Data Portal – Hourly Public Transport]"
                "(https://data.ibb.gov.tr/dataset/hourly-public-transport-data-set)")

# One tab per step of the workflow
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📋 1 · Data Overview", "📊 2 · Visualization", "🧹 3 · Pre-processing",
    "⭐ 4 · Feature Importance", "🤖 5 · Model", "🔮 6 · Prediction"])

with tab1:
    st.header("Data Overview")

    st.subheader("The problem and why it matters")
    st.markdown("""
İstanbul's public transport carries millions of trips every day. Knowing **when and where
a line will be crowded** helps:
- **İBB / İETT / Metro İstanbul** to plan extra vehicles and staff at the right hours,
- **passengers** to choose a quieter time or line, and travel more comfortably,
- the city to use its transport capacity better (sustainability, smart mobility).

This app predicts the **crowd level** of a line for a given **day and hour**.
""")

    st.subheader("Dataset")
    st.markdown("""
- **Name:** Hourly Public Transport Data Set (Saatlik Toplu Ulaşım Veri Seti)
- **Publisher:** BELBİM A.Ş. / İBB Açık Veri Portalı
- **Source:** [data.ibb.gov.tr/dataset/hourly-public-transport-data-set](https://data.ibb.gov.tr/dataset/hourly-public-transport-data-set)
- **Period used:** November 2023 (a normal school-term month)
- **Preparation:** the original file (~16 million rows, 1.6 GB) was summarised with
  `prepare_data.py`: boardings were added up per line, date and hour. We kept the
  **50 busiest lines** plus **4 bus lines to Vezneciler / İstanbul University**
  (36V, 38B, 50V, 86V). No personal data is included.
""")

    st.subheader("What does one row represent?")
    st.info("One row = **one line** (bus, metro, tram, Marmaray or ferry) "
            "on **one day** at **one hour**, with the total number of boardings in that hour.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Target variable** (what we predict)")
        st.markdown(f"- `{TARGET}`: **Quiet** (< 700 boardings), **Normal** (700–2,000), "
                    "**Crowded** (> 2,000)")
    with c2:
        st.markdown("**Predictive variables** (what the model uses)")
        st.markdown("- `line_name`: line code (e.g. M2, 34, MARMARAY)\n"
                    "- `road_type`: OTOYOL (road), RAYLI (rail), DENİZ (sea)\n"
                    "- `day_of_week`: Monday … Sunday\n"
                    "- `is_weekend`: Yes / No\n"
                    "- `hour`: 0 – 23")
    st.caption("Note: the crowd level is based on the **number of boardings**, not on the "
               "size of the vehicle. A metro carries far more people than a bus, so bus "
               "lines are more often Quiet or Normal.")
    st.warning("`total_boardings` and `date` are **not** used as predictors: the target "
               "is calculated from `total_boardings` (using it would be data leakage), "
               "and `date` is only used to create `day_of_week` and `is_weekend`.")

    st.subheader("Data preview")
    st.dataframe(df.head(10))
    st.write(f"**Shape:** {df.shape[0]:,} rows × {df.shape[1]} columns")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Data types**")
        st.dataframe(df.dtypes.astype(str).rename("dtype"))
    with c2:
        st.markdown("**Summary of numeric columns** (`describe()`)")
        st.dataframe(df.describe().round(1))

    st.subheader("Class distribution of the target")
    counts = df[TARGET].value_counts().reindex(CLASS_ORDER)
    c1, c2 = st.columns([1, 2])
    with c1:
        st.dataframe(pd.DataFrame({"count": counts,
                                   "share (%)": (counts / len(df) * 100).round(1)}))
    with c2:
        fig, ax = plt.subplots(figsize=(6, 2.8))
        sns.barplot(x=counts.index, y=counts.values, hue=counts.index,
                    palette=CROWD_COLORS, legend=False, ax=ax)
        ax.set_title("Number of line-hours per crowd level")
        ax.set_xlabel("Crowd level (target)")
        ax.set_ylabel("Count")
        st.pyplot(fig)
    st.caption("Normal is the largest class (about 45%), Quiet is about 30% and Crowded "
               "about 25%. No class is very rare, so accuracy is a reasonable measure, "
               "but we keep the class sizes in mind when we read the model results.")

with tab2:
    st.header("Data Visualization")
    st.write("Three chart types: a histogram, a box plot and a scatter plot. "
             "Each chart has a short explanation next to it.")

    # ---------- 1) Histogram ----------
    st.subheader("1 · Histogram: how are hourly boardings distributed?")
    c1, c2 = st.columns([3, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(data=df, x="total_boardings", bins=40, log_scale=True,
                     color=PRIMARY, ax=ax)
        ax.axvline(700, color=CROWD_COLORS["Quiet"], linestyle="--", label="700 (Quiet / Normal)")
        ax.axvline(2000, color=CROWD_COLORS["Crowded"], linestyle="--", label="2,000 (Normal / Crowded)")
        ax.set_title("Distribution of hourly boardings (log scale)")
        ax.set_xlabel("Total boardings in one hour (log scale)")
        ax.set_ylabel("Number of rows")
        ax.legend()
        st.pyplot(fig)
    with c2:
        st.markdown("""
**What it shows:** how many line-hours have few or many boardings.

**What we see:** the data is strongly **right-skewed** (skewness ≈ 3.9): most hours have
a few hundred to a few thousand boardings, but some metro and Marmaray hours reach
**tens of thousands**. That is why the x-axis uses a log scale.

**Meaning for classification:** the dashed lines are our class limits. They split the
data into three groups that are not too small, so every class has enough examples to learn from.
""")

    # ---------- 2) Box plot ----------
    st.subheader("2 · Box plot: at which hours is each crowd level seen?")
    c1, c2 = st.columns([3, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(data=df, x=TARGET, y="hour", order=CLASS_ORDER,
                    hue=TARGET, palette=CROWD_COLORS, legend=False, ax=ax)
        ax.set_title("Hour of the day by crowd level")
        ax.set_xlabel("Crowd level (target)")
        ax.set_ylabel("Hour of the day (0–23)")
        st.pyplot(fig)
    with c2:
        st.markdown("""
**What it shows:** the spread of the **hour** for each class of the target.

**What we see:** **Quiet** hours have a much lower median (about **08:00**) and a very
wide box, because they include the **night and early-morning** hours. **Normal** and
**Crowded** are concentrated in the **daytime** (median about **14:00**).

**Meaning for classification:** `hour` clearly separates Quiet from the other two
classes, but it cannot separate Normal from Crowded alone, so the model also needs
the **line** and the **day**.
""")

    # ---------- 3) Scatter plot ----------
    st.subheader("3 · Scatter plot: hour vs. boardings, coloured by crowd level")
    road = st.selectbox("Choose a transport type",
                        ["All", "OTOYOL (road)", "RAYLI (rail)", "DENİZ (sea)"])
    plot_df = df if road == "All" else df[df["road_type"] == road.split(" ")[0]]
    plot_df = plot_df.sample(min(4000, len(plot_df)), random_state=42)  # fewer points = readable
    c1, c2 = st.columns([3, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.scatterplot(data=plot_df, x="hour", y="total_boardings", hue=TARGET,
                        hue_order=CLASS_ORDER, palette=CROWD_COLORS, alpha=0.6, s=18, ax=ax)
        ax.set_yscale("log")
        ax.set_title(f"Hour vs. boardings ({road}, random sample)")
        ax.set_xlabel("Hour of the day")
        ax.set_ylabel("Total boardings (log scale)")
        st.pyplot(fig)
    with c2:
        st.markdown("""
**What it shows:** each dot is one line-hour; colour = crowd level.

**What we see:** a clear **daily pattern**: boardings fall at night (01:00–05:00),
rise sharply in the **morning peak (07:00–08:00)** and stay high until the
**evening peak (16:00–18:00)**. Choosing **RAYLI** shows that rail lines are
almost always Crowded in the daytime, while road and sea lines are mostly Normal.

**Meaning for classification:** both **hour** and **transport type / line** are
useful predictors, which supports the variables we chose.
""")

with tab3:
    st.header("Data Pre-processing")
    st.info("The techniques here are **shown on the whole dataset** to explain the data. "
            "For the model (Tab 5), every step that learns from the data is placed inside a "
            "scikit-learn **Pipeline** and fitted on the **training set only** (no data leakage).")

    # ---------- 1) Missing values ----------
    st.subheader("1 · Missing value detection")
    c1, c2 = st.columns([1, 2])
    with c1:
        st.dataframe(df.isnull().sum().rename("missing values"))
    with c2:
        st.markdown("""
We checked every column with `df.isnull().sum()`.
**There are no missing values** in our prepared data, so **no imputation is needed**.

**Removed variable: `town`.** The original İBB file has a `town` (district) column, but
it has missing values (about 2.5% of rows) and, more importantly, it is **not reliable for
bus lines**: most bus lines are recorded as **BAKIRKÖY**, no matter where they run. A
predictor with wrong values would mislead the model, so we **did not use** it.
""")

    # ---------- 2) Discretization ----------
    st.subheader("2 · Discretization (binning): creating the target")
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("**Before** (number) → **After** (category)")
        st.dataframe(df[["total_boardings", TARGET]].sample(8, random_state=1))
    with c2:
        st.markdown("""
Our original value `total_boardings` is a **number**, but the project needs a
**classification** task (a category). We used **binning** with `pd.cut`:

| total_boardings | crowd_level |
|---|---|
| less than 700 | Quiet |
| 700 – 2,000 | Normal |
| more than 2,000 | Crowded |

The limits are **fixed by us** (not calculated from the data, e.g. not quantiles),
so this step **cannot cause data leakage**. After this, `total_boardings` is **removed**
from the predictors, because the target is made from it.
""")

    # ---------- 3) Encoding ----------
    st.subheader("3 · Encoding of categorical variables (one-hot encoding)")
    example = df[["road_type", "is_weekend", "hour"]].drop_duplicates("road_type").head(3)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Before:** text values")
        st.dataframe(example, hide_index=True)
    with c2:
        st.markdown("**After:** one 0/1 column per category")
        st.dataframe(pd.get_dummies(example, columns=["road_type", "is_weekend"],
                                    dtype=int), hide_index=True)
    st.markdown("""
Machine learning models work with **numbers**, but 4 of our 5 predictors are **text**
(`line_name`, `road_type`, `day_of_week`, `is_weekend`). **One-hot encoding**
turns each category into its own 0/1 column. We do **not** use numbers like
Monday = 1, Tuesday = 2, because that would invent an order that does not exist.

In the model this is done with `OneHotEncoder(handle_unknown="ignore")` inside the
Pipeline, so the list of categories is learned from the **training set only**.
""")

    # ---------- 4) Scale check ----------
    st.subheader("4 · Scale check: do we need normalization?")
    c1, c2 = st.columns([1, 2])
    with c1:
        st.dataframe(df[["hour"]].describe().round(1))
    with c2:
        st.markdown("""
After encoding, our predictors are:
- `hour` → range **0 to 23**,
- all other columns → **0 or 1** (one-hot).

**Decision: no normalization.** We use a **Random Forest** (Tab 5). It splits on
values one variable at a time (e.g. "hour < 7?"), so the **scale of a variable does not
matter**. Normalization would only be needed for a **distance-based** model such as
**kNN**, where a variable with bigger numbers would dominate the distance.
""")

    # ---------- Note on outliers and correlation ----------
    st.subheader("Note: outliers and correlation")
    st.markdown("""
- **Outliers:** `total_boardings` has very large values (metro rush hours, see Tab 2).
  We **keep** them, because they are **real**, not errors, and this column is not a predictor.
- **Correlation heatmap:** we have only **one numeric predictor** (`hour`), so a
  correlation matrix between predictors would not be meaningful. Instead, we measure how
  important each predictor is in **Tab 4**.
""")

with tab4:
    st.header("Feature Importance & Selection")
    st.markdown("""
**Technique: Random Forest feature importance** (`feature_importances_`), computed on the
**training set only** (the same Random Forest Pipeline as in Tab 5, `random_state=42`).

**Why this technique?** 4 of our 5 predictors are **categorical**. Correlation needs numeric
variables, and we have only one (`hour`). Random Forest importance works with categorical
(one-hot encoded) and numeric variables together, so it fits our data best.
""")

    # Importance of every one-hot column -> add them up per original variable
    names = model.named_steps["preprocess"].get_feature_names_out()
    imp = pd.Series(model.named_steps["classifier"].feature_importances_, index=names)

    def original_name(col):
        for f in PREDICTORS:
            if col.startswith("cat__" + f + "_") or col == "remainder__" + f:
                return f
        return col

    importance = (imp.groupby(original_name).sum()
                     .sort_values(ascending=False).rename("importance"))

    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("**Ranking (sorted)**")
        st.dataframe((importance * 100).round(1).rename("importance (%)"))
    with c2:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        sns.barplot(x=importance.values * 100, y=importance.index, color=PRIMARY, ax=ax)
        ax.set_title("Random Forest feature importance (training set)")
        ax.set_xlabel("Importance (%)")
        ax.set_ylabel("Predictor")
        st.pyplot(fig)
    st.caption("The importance of one variable = the sum of the importances of its one-hot columns.")

    st.subheader("Interpretation")
    st.markdown(f"""
- **`hour` is by far the most important predictor** ({importance['hour']*100:.0f}%).
  This matches Tab 2: night hours are Quiet, and rush hours (07–08, 16–18) are busy.
- **`line_name` and `road_type` come next.** Which line it is decides how many people
  it uses: a metro line is much busier than a bus line. These two are **related**
  (every line has one transport type), so they **share** their importance.
- **`day_of_week` and `is_weekend` are the least important.** Weekends are quieter
  (Tab 2), but the difference is smaller than the difference between hours or lines.

This ranking makes sense for our problem: crowding depends mostly on **when** (hour) and
**where / which line**, and less on the day.
""")

    st.subheader("Feature selection check: do we need all 5 predictors?")
    top3 = list(importance.index[:3])
    model_top3 = train_model(X_train, y_train, top3)
    acc_all = accuracy_score(y_test, model.predict(X_test[PREDICTORS]))
    acc_top3 = accuracy_score(y_test, model_top3.predict(X_test[top3]))
    st.dataframe(pd.DataFrame({
        "features used": [", ".join(PREDICTORS), ", ".join(top3)],
        "test accuracy (%)": [round(acc_all * 100, 1), round(acc_top3 * 100, 1)]},
        index=["All 5 predictors", "Top 3 predictors"]))
    st.markdown(f"""
Without the two least important variables the accuracy changes from **{acc_all*100:.1f}%**
to **{acc_top3*100:.1f}%**. So even the "least important" variables still help (weekends
behave differently). **We keep all 5 predictors** for the final model.
""")

with tab5:
    st.header("Classification Model")

    st.subheader("1 · Train / test split")
    st.markdown(f"""
The data is split into **80% training** ({len(X_train):,} rows) and **20% test**
({len(X_test):,} rows) with `random_state=42`. `stratify=y` keeps the same share of
Quiet / Normal / Crowded in both parts. The model **learns only from the training set**;
the test set is kept aside to measure how well it works on **new, unseen data**.
""")

    st.subheader("2 · Model: Random Forest, inside a Pipeline")
    st.markdown("""
**Why Random Forest and not kNN?**
- Most of our predictors are **categorical** (one-hot → many 0/1 columns). kNN measures
  **distances**, which are not very meaningful between 0/1 columns, and it would need scaling.
- Random Forest works well with **mixed** categorical and numeric data, **does not need
  normalization** (see the scale check in Tab 3), and gives **feature importances** (Tab 4).
- It combines **100 decision trees** that each vote; the majority vote is the prediction,
  which makes it more stable than a single tree.

**No data leakage:** one-hot encoding and the model are in **one Pipeline**, which is
fitted on the **training set only**. The test set and the user's input (Tab 6) go through
the **same fitted Pipeline**.
""")
    st.code("""X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = Pipeline([
    ("preprocess", ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
        remainder="passthrough")),                  # hour: no scaling needed
    ("classifier", RandomForestClassifier(n_estimators=100, random_state=42)),
])
model.fit(X_train, y_train)     # learns from the training set only
y_pred = model.predict(X_test)  # test set uses the same fitted steps""", language="python")

    st.subheader("3 · Results on the test set")
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", f"{accuracy*100:.1f}%")
    c2.metric("Error rate", f"{error_rate*100:.1f}%")

    c1, c2 = st.columns(2)
    with c1:
        cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap=sns.light_palette(PRIMARY, as_cmap=True),
                    xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER, ax=ax)
        ax.set_title("Confusion matrix (test set)")
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        st.pyplot(fig)
    with c2:
        report = classification_report(y_test, y_pred, labels=CLASS_ORDER, output_dict=True)
        st.markdown("**Results per class**")
        st.dataframe(pd.DataFrame(report).T.loc[CLASS_ORDER, ["precision", "recall", "f1-score"]]
                     .round(2))
        st.markdown("""
**How to read it:** the diagonal of the confusion matrix shows the **correct** predictions.
Most mistakes are between **neighbouring** classes (Quiet ↔ Normal, Normal ↔ Crowded),
which makes sense: an hour with 1,950 boardings (Normal) is very close to one with
2,050 (Crowded). The model almost never confuses Quiet with Crowded.
""")

with tab6:
    st.header("Make a Prediction")
    st.write("Choose a line, a day and an hour. The app predicts how crowded the line will be.")

    # Every line has one transport type -> filled in automatically
    line_info = df.drop_duplicates("line_name").set_index("line_name")[["road_type"]]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    c1, c2 = st.columns([2, 1])
    with c1:
        with st.form("prediction_form"):
            line = st.selectbox("Line", sorted(line_info.index))
            day = st.selectbox("Day of the week", days)
            hour = st.slider("Hour of the day", 0, 23, 8)
            submitted = st.form_submit_button("Predict crowd level")

        road_type = line_info.loc[line, "road_type"]
        is_weekend = "Yes" if day in ["Saturday", "Sunday"] else "No"
        st.caption(f"Filled in automatically: transport type = **{road_type}**, "
                   f"weekend = **{is_weekend}**")

    with c2:
        st.markdown("**How reliable is it?**")
        st.metric("Model accuracy", f"{accuracy*100:.1f}%")
        st.metric("Error rate", f"{error_rate*100:.1f}%")

    if submitted:
        # One row with the same columns as the training data
        user_input = pd.DataFrame([{
            "line_name": line, "road_type": road_type,
            "day_of_week": day, "is_weekend": is_weekend, "hour": hour}])[PREDICTORS]

        # The same fitted Pipeline (same one-hot encoding) is applied to the user's input
        prediction = model.predict(user_input)[0]
        probabilities = pd.Series(model.predict_proba(user_input)[0],
                                  index=model.classes_).reindex(CLASS_ORDER)

        st.markdown(
            f'<div class="result-card" style="background:{CROWD_COLORS[prediction]}">'
            f'{ICONS[prediction]} Predicted crowd level: {prediction}'
            f'<span>Line {line} · {day} · {hour:02d}:00 · '
            f'confidence {probabilities[prediction]*100:.0f}%</span></div>',
            unsafe_allow_html=True)

        fig, ax = plt.subplots(figsize=(6, 2.5))
        sns.barplot(x=probabilities.values * 100, y=probabilities.index,
                    hue=probabilities.index, palette=CROWD_COLORS,
                    legend=False, ax=ax)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Probability (%)")
        ax.set_ylabel("")
        ax.set_title("Class probabilities (share of the 100 trees voting for each class)")
        st.pyplot(fig)
