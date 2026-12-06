# COVID-19 Trends and Seven-Day Forecast

This Python assignment uses the course-supplied `covid_19_clean_complete.csv`: 49,068 records from 22 January to 27 July 2020. It analyzes reported cases, deaths, and recoveries in India and worldwide, then forecasts daily reported cases for 28 July through 3 August 2020.

- [Interactive Plotly report](COVID19_Trend_Report.html). Download and open the HTML in a browser.
- [Python analysis](covid_analysis.py)
- [Seven-day forecasts](seven_day_forecasts.csv)
- [Validation metrics](validation_metrics.csv)
- [Daily trends](daily_trends.csv) and [rolling backtest](forecast_backtest.csv)

Pandas combines the supplied CSV and the included Excel extract for India. The workbook is derived from the same course file. India contributes once to worldwide totals. The Prophet model is compared with a weekday-naive baseline at six rolling origins for each region.

Reproduce with `python -m pip install -r requirements.txt` and `python covid_analysis.py`. The optional `python prepare_india_extract.py` recreates the Excel workbook.
