# COVID-19 Trend Analysis with Python

This assignment compares reported COVID-19 cases, deaths, and recoveries in India and worldwide. It uses pandas for CSV and Excel integration, Plotly for interactive charts, and Prophet for a seven-day historical case forecast.

| File | Contents |
|---|---|
| [COVID19_Trend_Report.html](COVID19_Trend_Report.html) | Interactive report with four charts, methods, findings, and model evaluation. Open the downloaded HTML in a browser. |
| [covid_analysis.py](covid_analysis.py) | Data preparation, descriptive analysis, rolling validation, forecasts, and report generation. |
| [seven_day_forecasts.csv](seven_day_forecasts.csv) | Seven daily Prophet predictions each for India and worldwide, with uncertainty intervals. |
| [validation_metrics.csv](validation_metrics.csv) | Prophet versus a weekday naive baseline across eight rolling forecast origins. |
| [daily_trends.csv](daily_trends.csv) | Merged daily series and derived case and recovery metrics. |
| [forecast_backtest.csv](forecast_backtest.csv) | Every held-out observation and model prediction. |

The source files are from the [Johns Hopkins CSSE COVID-19 archive](https://github.com/CSSEGISandData/COVID-19/tree/master/csse_covid_19_data/csse_covid_19_time_series). The Excel workbook is an extraction of India records from those CSVs. Worldwide totals include India once. Recovery trends are cut off on 31 July 2021 because of uneven reporting. The forecast is relative to the archive endpoint in March 2023.

Install the pinned packages from `requirements.txt`, then run `python covid_analysis.py` in the project directory. The optional `python prepare_india_extract.py` regenerates the included Excel workbook.
