"""Create the India Excel extract from the original Johns Hopkins CSVs."""
from functools import reduce
import pandas as pd

tables = []
for metric in ("confirmed", "deaths", "recovered"):
    raw = pd.read_csv(f"{metric}_global.csv")
    dates = [column for column in raw if column[0].isdigit()]
    india = raw.loc[raw["Country/Region"].eq("India"), dates]
    if india.empty:
        raise ValueError("India is absent from the source file.")
    tables.append(pd.DataFrame({"date": pd.to_datetime(dates, format="%m/%d/%y"),
                                metric: india.sum().to_numpy(dtype="int64")}))
merged = reduce(lambda x, y: x.merge(y, on="date", validate="one_to_one"), tables)
metadata = pd.DataFrame({"Field": ["Provenance", "Geography", "Units"],
                         "Description": ["India rows extracted from the bundled JHU CSV snapshots",
                                         "India nationwide", "Cumulative reported counts"]})
with pd.ExcelWriter("india_jhu_extract.xlsx", engine="openpyxl") as writer:
    merged.to_excel(writer, index=False, sheet_name="Daily counts")
    metadata.to_excel(writer, index=False, sheet_name="Provenance")
