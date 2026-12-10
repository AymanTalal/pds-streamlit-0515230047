"""
prepare_data.py
Turns the big İBB file (1.6 GB, ~16 million rows) into a small CSV for the app.
Run once on your computer:  python prepare_data.py
Source: İBB Açık Veri - Hourly Public Transport Data Set (BELBİM A.Ş.)
https://data.ibb.gov.tr/dataset/hourly-public-transport-data-set
"""
import pandas as pd

RAW_FILE = "data/raw/hourly_transportation_202311.csv"
OUT_FILE = "data/ibb_crowd.csv"
TOP_N_LINES = 50          # keep the 50 busiest lines ...
EXTRA_LINES = ["36V", "38B", "50V", "86V"]   # ... plus these lines to Vezneciler (İstanbul University)

# 1) Read only the columns we need, in pieces (chunks) of 1 million rows,
#    because the whole file does not fit comfortably in memory.
cols = ["transition_date", "transition_hour", "road_type",
        "line_name", "number_of_passage"]
# Note: the original file also has a 'town' column, but for bus lines it is not reliable
# (most bus lines show BAKIRKOY wherever they run), so we do not use it.

pieces = []
for chunk in pd.read_csv(RAW_FILE, usecols=cols, chunksize=1_000_000,
                         dtype={"transition_hour": int}):
    # 2) For each chunk, add up the boardings per line / date / hour / town
    part = (chunk.groupby(["line_name", "road_type",
                           "transition_date", "transition_hour"])
                 ["number_of_passage"].sum().reset_index())
    pieces.append(part)
    print("chunk done, rows so far:", sum(len(p) for p in pieces))

df = pd.concat(pieces)

# 3) The same group can appear in two chunks -> add them up once more
# 4) Now one row = one line, one date, one hour
df = (df.groupby(["line_name", "road_type", "transition_date", "transition_hour"])
        ["number_of_passage"].sum().reset_index())

# 5) Keep the 50 busiest lines + the extra Vezneciler lines
top_lines = list(df.groupby("line_name")["number_of_passage"].sum()
                   .nlargest(TOP_N_LINES).index)
df = df[df["line_name"].isin(top_lines + EXTRA_LINES)]

# 6) New columns from the date
df["transition_date"] = pd.to_datetime(df["transition_date"])
df["day_of_week"] = df["transition_date"].dt.day_name()
df["is_weekend"] = df["day_of_week"].isin(["Saturday", "Sunday"]).map({True: "Yes", False: "No"})

# 7) Tidy names and save
df = df.rename(columns={"transition_date": "date", "transition_hour": "hour",
                        "number_of_passage": "total_boardings"})
df = df[["date", "line_name", "road_type", "day_of_week",
         "is_weekend", "hour", "total_boardings"]]
df.to_csv(OUT_FILE, index=False)
print("Saved", OUT_FILE, "with shape", df.shape)
