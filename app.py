"""Simple Mann-Kendall trend test web app.

Install:  pip install streamlit pandas numpy scipy pymannkendall openpyxl xlrd
Run:      streamlit run app.py
"""
import csv
import io

import numpy as np
import pandas as pd
import pymannkendall as mk
import streamlit as st
from scipy.stats import theilslopes

st.set_page_config(page_title="Mann-Kendall Trend Test")
st.title("Mann-Kendall Trend Test")

# 1. Time step
step = st.radio("What kind of time series are you giving?",
                ["Hourly (data logger)", "Daily", "Monthly", "Yearly"],
                index=None, horizontal=True)
if step is None:
    st.info("Select the time step to continue.")
    st.stop()
hourly = step.startswith("Hourly")
if hourly:
    step = st.radio("Average the hourly readings to",
                    ["Daily", "Monthly", "Yearly"], horizontal=True)

# 2. Upload
file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx", "xls"])
if file is None:
    st.stop()


def read_table(f):
    """Read the file and skip any logger info lines above the header row."""
    if f.name.lower().endswith(".csv"):
        content = f.getvalue()
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = content.decode("latin-1")
        rows = list(csv.reader(io.StringIO(text)))
        raw = pd.DataFrame(rows)
    else:
        raw = pd.read_excel(f, header=None)
    for i in range(min(len(raw), 100)):
        cells = [str(v).strip().lower() for v in raw.iloc[i]]
        filled = [c for c in cells if c not in ("", "nan", "none")]
        if len(filled) >= 2 and any(c.startswith(("date", "year", "time")) for c in filled):
            table = raw.iloc[i + 1:].copy()
            table.columns = [str(v).strip() if str(v).strip() not in ("", "nan", "None")
                             else f"column {j + 1}" for j, v in enumerate(raw.iloc[i])]
            table = table.replace("", np.nan).dropna(axis=1, how="all").dropna(how="all")
            return table.reset_index(drop=True)
    raise ValueError("No header row found. It needs a column name starting with Date, Year or Time.")


try:
    df = read_table(file)
except Exception as e:
    st.error(f"Could not read the file: {e}")
    st.stop()

if df.shape[1] < 2 or df.empty:
    st.error("The file needs a header row, data rows and at least two columns.")
    st.stop()
if df.columns.duplicated().any():
    st.error("Two columns have the same name. Please rename one.")
    st.stop()

st.subheader("Data preview")
st.dataframe(df.head().astype(str), hide_index=True)


def guess(words, options):
    for w in words:
        for i, c in enumerate(options):
            if w in str(c).lower():
                return i
    return 0


cols = list(df.columns)
date_col = st.selectbox("Date / year column", cols, index=guess(["date", "year", "time"], cols))
others = [c for c in cols if c != date_col]
value_col = st.selectbox("Value column", others,
                         index=guess(["distance", "water", "level", "depth"], others))
dayfirst = False
if step != "Yearly" or hourly:
    order = st.radio("Date order in the file",
                     ["Month first (06/21/2024)", "Day first (21/06/2024)"], horizontal=True)
    dayfirst = order.startswith("Day")


def parse_dates(s):
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    text = s.astype(str).str.strip()
    if step == "Yearly" and text.str.fullmatch(r"\d{4}(\.0)?").mean() > 0.5:
        return pd.to_datetime(text.str[:4], format="%Y", errors="coerce")
    # Year-first (ISO) dates, including real Excel date cells, must not be read as day-first
    iso = text.str.match(r"\d{4}[-/]")
    out = pd.to_datetime(text.where(iso), format="mixed", errors="coerce")
    other = pd.to_datetime(text.where(~iso), format="mixed", dayfirst=dayfirst, errors="coerce")
    return out.fillna(other)


data = pd.DataFrame({"date": parse_dates(df[date_col]),
                     "value": pd.to_numeric(df[value_col], errors="coerce")})

bad_dates = int(data["date"].isna().sum())
if bad_dates:
    st.warning(f"{bad_dates} rows have unreadable dates and were removed.")
data = data.dropna(subset=["date"]).sort_values("date")
if data.empty:
    st.error("No readable dates. Check the date column and date order.")
    st.stop()
st.write(f"**Readings:** {len(data)}, from {data['date'].min()} to {data['date'].max()}")

if hourly:
    exact = int(data.duplicated().sum())
    if exact:
        st.warning(f"{exact} duplicate readings were removed.")
        data = data.drop_duplicates()

# One value per time step
period = {"Daily": "D", "Monthly": "M", "Yearly": "Y"}[step]
data["period"] = data["date"].dt.to_period(period)
repeats = int(data["period"].duplicated().sum())
if repeats and not hourly:
    st.warning(f"{repeats} extra rows fall in an already used {step.lower()} step. "
               "Values in the same step were averaged. Check the time step and date order.")
series = data.groupby("period")["value"].mean()

if hourly:
    counts = data.dropna(subset=["value"]).groupby("period").size()
    full_hours = pd.Series([(p.end_time - p.start_time).total_seconds() / 3600
                            for p in series.index], index=series.index).round()
    coverage = counts.reindex(series.index, fill_value=0) / full_hours * 100
    min_cov = st.slider(f"Minimum hourly coverage to keep a {step.lower()} average (%)",
                        0, 100, 75)
    low = coverage < min_cov
    if low.any():
        st.warning(f"{int(low.sum())} {step.lower()} steps are below {min_cov}% coverage "
                   "and are treated as missing.")
    series = series.mask(low)

if series.count() < 4:
    st.error(f"At least 4 valid {step.lower()} values are needed, found {series.count()}. "
             "Choose a shorter averaging step, lower the coverage limit or upload a longer record.")
    st.stop()

full = series.reindex(pd.period_range(series.index.min(), series.index.max(), freq=period))
valid = full.dropna()

# 3. Basic stats
st.header("Basic statistics")
c1, c2, c3 = st.columns(3)
c1.metric("Valid values", len(valid))
c2.metric("Missing steps", int(full.isna().sum()))
c3.metric("Missing %", f"{full.isna().mean() * 100:.1f}")
st.write(f"**Period:** {full.index.min()} to {full.index.max()}")

stats = valid.describe().rename({"50%": "median", "25%": "25th percentile",
                                 "75%": "75th percentile", "std": "std dev"})
stats["skewness"] = valid.skew()
stats["CV (%)"] = valid.std() / valid.mean() * 100 if valid.mean() != 0 else np.nan
st.dataframe(stats.round(3).rename("value").to_frame())

st.subheader("Time series")
chart = pd.DataFrame({value_col: full.values}, index=full.index.to_timestamp())
st.line_chart(chart)

# 4. Mann-Kendall test
st.header("Mann-Kendall test")
alpha = st.selectbox("Significance level (alpha)", [0.01, 0.05, 0.10], index=1)

if len(valid) > 15000:
    st.error("Series is too long for this simple app (limit 15,000 values). "
             "Aggregate it to monthly or yearly first.")
    st.stop()
if len(valid) < 10:
    st.warning("Fewer than 10 values: treat the result with caution.")
if valid.nunique() == 1:
    st.error("All values are identical, so there is no trend to test.")
    st.stop()

if not st.button("Run test", type="primary"):
    st.stop()

result = mk.original_test(valid.values, alpha=alpha)

# Sen's slope against real time, so gaps are respected
t = valid.index.to_timestamp()
if step == "Yearly":
    years = t.year.to_numpy(dtype=float)
elif step == "Monthly":
    years = t.year.to_numpy() + (t.month.to_numpy() - 1) / 12
else:
    years = (t - t[0]).days.to_numpy() / 365.25
slope = theilslopes(valid.values, years)[0]

if result.h:
    st.success(f"Significant {result.trend} trend at alpha = {alpha}")
else:
    st.info(f"No significant trend at alpha = {alpha}")

table = pd.DataFrame({
    "Result": [result.trend, "< 0.0001" if result.p < 0.0001 else f"{result.p:.4f}", f"{result.z:.3f}", f"{result.Tau:.3f}",
               f"{result.s:.0f}", f"{result.var_s:.1f}", f"{slope:.4g}"]},
    index=["Trend", "p-value", "Z statistic", "Kendall's tau", "S statistic",
           "Variance of S", "Sen's slope (value units per year)"])
st.table(table)

st.subheader("How to read this")
st.markdown(f"""
- **p-value**: if below alpha ({alpha}), the trend is statistically significant.
- **Z / S**: positive means values tend to rise over time, negative means they tend to fall.
- **Kendall's tau**: ranges from -1 to +1. Further from 0 means a more consistent trend.
- **Sen's slope**: typical change per year, in the units of your data.
- **"No trend"** means there is not enough evidence of one, not proof that none exists.
- **Direction is not good or bad by itself**: for *distance to water* (groundwater depth), a rising trend means the water table is falling.
- **Assumption**: values should be independent. Autocorrelation can make results look more significant than they are.
""")

if step != "Yearly":
    st.warning("Daily and monthly data usually have seasonality and autocorrelation, "
               "which this simple test does not handle. Interpret with care.")
