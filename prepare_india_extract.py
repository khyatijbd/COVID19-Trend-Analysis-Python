"""Create a daily India workbook from the supplied course CSV."""
import pandas as pd

raw = pd.read_csv("covid_19_clean_complete.csv", parse_dates=["Date"])
india = raw.loc[raw["Country/Region"].eq("India")]
if india.empty:
    raise ValueError("India is absent from the course CSV.")
metrics = ["Confirmed", "Deaths", "Recovered"]
daily = india.groupby("Date", as_index=False)[metrics].sum()
daily.columns = daily.columns.str.lower()
metadata = pd.DataFrame({"Field": ["Source", "Geography", "Units"],
                         "Description": ["Course-supplied covid_19_clean_complete.csv",
                                         "India", "Cumulative reported counts"]})
with pd.ExcelWriter("india_course_extract.xlsx", engine="openpyxl") as writer:
    daily.to_excel(writer, index=False, sheet_name="Daily counts")
    metadata.to_excel(writer, index=False, sheet_name="Provenance")
