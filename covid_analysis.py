"""Historical COVID-19 trend analysis and seven-day Prophet forecasts."""
from pathlib import Path
import argparse
import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from prophet import Prophet

METRICS = ("confirmed", "deaths", "recovered")
RECOVERY_END = pd.Timestamp("2021-07-31")
HORIZON = 7
LOOKBACK = 180
ORIGINS = 8
COLORS = {"Worldwide": "#14667d", "India": "#b74325"}


def load_panel(folder):
    """Read three CSV series and join the India Excel extract on daily date."""
    india = pd.read_excel(folder / "india_jhu_extract.xlsx", parse_dates=["date"])
    world_parts = []
    for metric in METRICS:
        raw = pd.read_csv(folder / f"{metric}_global.csv")
        date_cols = [column for column in raw if column[0].isdigit()]
        dates = pd.to_datetime(date_cols, format="%m/%d/%y")
        values = raw[date_cols].apply(pd.to_numeric, errors="raise")
        if values.isna().any().any():
            raise ValueError(f"Missing source counts for {metric}")
        india_mask = raw["Country/Region"].eq("India")
        np.testing.assert_array_equal(
            india.set_index("date").loc[dates, metric].astype("int64"),
            values.loc[india_mask].sum().to_numpy(dtype="int64"),
        )
        others = values.loc[~india_mask].sum().astype("int64")
        world_parts.append(pd.Series(others.to_numpy(), index=dates, name=metric))
    outside_india = pd.concat(world_parts, axis=1).rename_axis("date").reset_index()
    merged = outside_india.merge(india, on="date", suffixes=("_outside", "_india"),
                                 validate="one_to_one")
    if len(merged) != len(outside_india) or len(merged) != len(india):
        raise ValueError("Dates do not align between CSVs and Excel.")
    world = pd.DataFrame({"date": merged.date, "region": "Worldwide"})
    for metric in METRICS:
        world[metric] = merged[f"{metric}_outside"] + merged[f"{metric}_india"]
    panel = pd.concat([world, india.assign(region="India")], ignore_index=True)
    panel = panel.sort_values(["region", "date"]).reset_index(drop=True)
    assert not panel.duplicated(["region", "date"]).any()
    assert panel.groupby("region").date.diff().dropna().eq(pd.Timedelta(days=1)).all()
    panel.loc[panel.date > RECOVERY_END, "recovered"] = np.nan
    grouped = panel.groupby("region", sort=False)
    for metric in METRICS:
        panel[f"daily_{metric}"] = grouped[metric].diff()
        panel[f"avg7_{metric}"] = panel.groupby("region")[f"daily_{metric}"].transform(
            lambda series: series.rolling(7, min_periods=7).mean())
    week_ago = grouped["confirmed"].shift(7)
    panel["confirmed_growth_7d_pct"] = (
        (panel.confirmed / week_ago.where(week_ago > 0) - 1) * 100
    )
    panel["reported_recovery_share_pct"] = (
        100 * panel.recovered / panel.confirmed.where(panel.confirmed > 0)
    )
    return panel


def forecast_prophet(history, dates):
    training = history.tail(LOOKBACK).dropna(subset=["daily_confirmed"])
    training = training[training.daily_confirmed >= 0]
    series = training[["date", "daily_confirmed"]].rename(
        columns={"date": "ds", "daily_confirmed": "y"})
    # Log scale limits extreme forecasts while preserving the day-of-week pattern.
    series["y"] = np.log1p(series.y)
    model = Prophet(weekly_seasonality=True, yearly_seasonality=False,
                    daily_seasonality=False, changepoint_prior_scale=.05,
                    interval_width=.80, uncertainty_samples=300)
    model.fit(series)
    np.random.seed(42)
    predicted = model.predict(pd.DataFrame({"ds": dates}))
    forecast = np.maximum(np.expm1(predicted[["yhat", "yhat_lower", "yhat_upper"]]), 0)
    forecast = forecast.round().astype("int64")
    return forecast.rename(columns={"yhat": "forecast_cases", "yhat_lower": "lower_80",
                                    "yhat_upper": "upper_80"})


def evaluate_and_forecast(panel):
    forecast_parts, eval_parts = [], []
    for region, frame in panel.groupby("region"):
        frame = frame.reset_index(drop=True)
        dates = pd.date_range(frame.date.max() + pd.Timedelta(days=1),
                              periods=HORIZON, freq="D")
        output = forecast_prophet(frame, dates).assign(region=region, date=dates)
        output["forecast_cumulative"] = int(frame.confirmed.iloc[-1]) + output.forecast_cases.cumsum()
        forecast_parts.append(output)
        for end in range(len(frame) - HORIZON * ORIGINS, len(frame), HORIZON):
            train, test = frame.iloc[:end], frame.iloc[end:end + HORIZON]
            prediction = forecast_prophet(train, test.date.to_numpy())
            baseline = train.daily_confirmed.tail(HORIZON).clip(lower=0).to_numpy()
            eval_parts.append(pd.DataFrame({
                "region": region, "origin": train.date.iloc[-1], "date": test.date.to_numpy(),
                "actual_net_cases": test.daily_confirmed.to_numpy(),
                "prophet_cases": prediction.forecast_cases.to_numpy(), "weekday_naive": baseline,
                "lower_80": prediction.lower_80.to_numpy(), "upper_80": prediction.upper_80.to_numpy(),
            }))
    forecasts = pd.concat(forecast_parts, ignore_index=True)
    backtest = pd.concat(eval_parts, ignore_index=True)
    rows = []
    for region, group in backtest.groupby("region"):
        scored = group[group.actual_net_cases >= 0]
        for label, prediction in [("Prophet", "prophet_cases"), ("Weekday naive", "weekday_naive")]:
            error = scored[prediction] - scored.actual_net_cases
            rows.append({"Region": region, "Model": label, "Days scored": len(scored),
                         "Negative revision days excluded": len(group) - len(scored),
                         "MAE": error.abs().mean(), "RMSE": np.sqrt(error.pow(2).mean()),
                         "WAPE (%)": 100 * error.abs().sum() / scored.actual_net_cases.abs().sum()})
    return forecasts, backtest, pd.DataFrame(rows)


def series_chart(panel, fields, titles, title):
    fig = make_subplots(rows=len(fields), cols=1, shared_xaxes=True, subplot_titles=titles)
    for index, field in enumerate(fields, start=1):
        for region, group in panel.groupby("region"):
            fig.add_scatter(x=group.date, y=group[field], name=region, mode="lines",
                            line_color=COLORS[region], legendgroup=region, showlegend=index == 1,
                            row=index, col=1)
    fig.update_layout(template="plotly_white", title=title, height=235 * len(fields) + 90,
                      hovermode="x unified", margin=dict(l=60, r=25, t=90, b=45))
    return fig


def forecast_chart(panel, forecasts):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=("India", "Worldwide"))
    for row, region in enumerate(("India", "Worldwide"), start=1):
        observed = panel[panel.region.eq(region)].tail(42)
        future = forecasts[forecasts.region.eq(region)]
        fig.add_scatter(x=observed.date, y=observed.daily_confirmed, mode="lines",
                        name="Observed net new cases", legendgroup="actual", showlegend=row == 1,
                        line_color=COLORS[region], row=row, col=1)
        fig.add_scatter(x=future.date, y=future.upper_80, mode="lines", line_width=0,
                        hoverinfo="skip", showlegend=False, row=row, col=1)
        fig.add_scatter(x=future.date, y=future.lower_80, mode="lines", line_width=0,
                        fill="tonexty", fillcolor="rgba(189,116,38,.21)", name="80% model interval",
                        legendgroup="interval", showlegend=row == 1, row=row, col=1)
        fig.add_scatter(x=future.date, y=future.forecast_cases, mode="lines+markers",
                        name="Prophet forecast", line=dict(color="#ad6117", dash="dash"),
                        legendgroup="forecast", showlegend=row == 1, row=row, col=1)
    fig.update_layout(template="plotly_white", height=640, title="Seven-day case forecasts",
                      hovermode="x unified", margin=dict(l=60, r=25, t=90, b=45))
    return fig


def build_report(panel, forecasts, scores, out):
    today = panel.date.max()
    latest = panel[panel.date.eq(today)]
    early = panel[panel.date.eq(RECOVERY_END)]
    summary = latest.merge(early[["region", "recovered", "reported_recovery_share_pct"]], on="region",
                           suffixes=("", "_historical"))
    summary = summary[["region", "confirmed", "deaths", "recovered_historical",
                       "reported_recovery_share_pct_historical"]]
    summary.columns = ["Region", "Confirmed at archive end", "Deaths at archive end",
                       "Reported recoveries on 31 Jul 2021", "Reported recovery share (%)"]
    totals = forecasts.groupby("region").forecast_cases.sum()
    peaks = []
    for region, group in panel.groupby("region"):
        case_peak = group.loc[group.avg7_confirmed.idxmax()]
        rec_peak = group.loc[group.avg7_recovered.idxmax()]
        peaks.append(f"<li><strong>{html.escape(region)}.</strong> The highest seven-day average "
                     f"of reported net new cases was {case_peak.avg7_confirmed:,.0f} on "
                     f"{case_peak.date:%d %b %Y}. Within the recovery window, the seven-day "
                     f"average of net new reported recoveries peaked at {rec_peak.avg7_recovered:,.0f} "
                     f"on {rec_peak.date:%d %b %Y}.</li>")
    chart_inputs = [
        series_chart(panel, ["confirmed", "deaths"], ["Confirmed cases", "Deaths"], "Cumulative reported counts"),
        series_chart(panel, ["avg7_confirmed", "confirmed_growth_7d_pct"],
                     ["Seven-day mean net new cases", "Seven-day change in cumulative confirmed cases (%)"],
                     "Reported infection trends"),
        series_chart(panel[panel.date.le(RECOVERY_END)],
                     ["avg7_recovered", "reported_recovery_share_pct"],
                     ["Seven-day mean net new recoveries", "Reported recoveries / confirmed cases (%)"],
                     "Reported recovery trends"),
        forecast_chart(panel, forecasts),
    ]
    figures = [chart.to_html(full_html=False, include_plotlyjs=index == 0,
                             config={"responsive": True, "displaylogo": False})
               for index, chart in enumerate(chart_inputs)]
    detail = forecasts[["region", "date", "forecast_cases", "lower_80", "upper_80",
                        "forecast_cumulative"]].copy()
    detail["date"] = detail.date.dt.strftime("%d %b %Y")
    detail.columns = ["Region", "Date", "New cases", "Lower 80%", "Upper 80%", "Cumulative forecast"]
    comparisons = []
    for region, group in scores.groupby("Region"):
        best = group.loc[group.MAE.idxmin()]
        comparisons.append(f"{region}: {best.Model} had the lower MAE ({best.MAE:,.0f} cases per day).")
    report = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>COVID-19 trends and forecasts</title>
<style>body{{margin:0;background:#eef4f5;color:#16323d;font:16px/1.55 system-ui}}
main{{max-width:1070px;margin:30px auto;background:white;padding:clamp(16px,4vw,48px);border-radius:16px}}
h1,h2{{line-height:1.18}} h1{{font-size:clamp(30px,5vw,54px);margin-bottom:0}}
h2{{margin-top:46px}} .sub{{color:#4e6570}} .table{{overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:14px}} th,td{{padding:8px;border-bottom:1px solid #dce6e9;text-align:right}}
th{{background:#e6f1f4}} td:first-child,th:first-child{{text-align:left}}</style>
<main><h1>COVID-19 trends and forecasts</h1><p class="sub">Worldwide and India · Python data science assignment</p>
<p>This historical analysis covers {panel.date.min():%d %b %Y} to {today:%d %b %Y}. Prophet
projects seven daily confirmed-case counts beyond the archive. The projection dates are historical
and the results describe reported cases in that archive.</p>
<h2>Data preparation</h2><p>Pandas combines three Johns Hopkins CSV tables with an India Excel extract
created from those same source files. India is excluded from the CSV subtotal before merging,
then added once to the worldwide series. All dates align and observations are unique by region and date.
The worldwide total includes India. Negative daily differences reflect reporting corrections, so they
are retained in historical trends and excluded when fitting and scoring a new-case model.</p>
<p>The recovery analysis ends on 31 July 2021 because reporting was phased out and coverage
varied by jurisdiction. The displayed recovery share uses cumulative reported recoveries divided
by cumulative confirmed cases. It cannot be interpreted as the probability that an individual recovers.</p>
<div class="table">{summary.to_html(index=False, border=0, float_format=lambda x: f"{x:,.2f}")}</div>
<h2>Reported infection and recovery trends</h2>
<ul>{''.join(peaks)}</ul>
<p>The infection trend uses reported net case counts and the seven-day percentage change in cumulative
confirmed cases. These measures depend on reporting and testing. They do not estimate transmission
rates or total infections.</p>{''.join(figures[:3])}
<h2>Seven-day Prophet forecast</h2>
<p>Prophet fits up to 180 recent days of log-transformed net new cases, with weekday seasonality
and a piecewise trend. Eight disjoint seven-day holdouts per region compare it with a weekday
naive baseline. Models train on the history available at each origin. The baseline repeats the
previous week's corresponding weekdays. The figures retain the requested Prophet outputs even
where the baseline performs better.</p>
<div class="table">{scores.to_html(index=False, border=0, float_format=lambda x: f"{x:,.2f}")}</div>
<p>{' '.join(comparisons)}</p>
{figures[3]}
<p>The forecast sums to {int(totals['Worldwide']):,} reported new cases worldwide, including
{int(totals['India']):,} in India. Case estimates are back-transformed, clipped at zero, and rounded
to whole counts. Intervals are model-based 80% ranges whose coverage is not guaranteed. Cumulative
point forecasts add projected new counts to the last reported total.</p>
<div class="table">{detail.to_html(index=False, border=0)}</div>
<h2>Limits and source</h2>
<p>Reporting interruptions, revisions, testing changes, and calendar effects can dominate daily
values. The model extrapolates recent reporting patterns over seven days. The Johns Hopkins series
was archived in March 2023.</p>
<p>Source: <a href="https://github.com/CSSEGISandData/COVID-19">Johns Hopkins University CSSE COVID-19 data archive</a>.</p>
</main></html>"""
    (out / "COVID19_Trend_Report.html").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    panel = load_panel(args.input)
    forecasts, backtest, scores = evaluate_and_forecast(panel)
    assert len(forecasts) == 14 and forecasts.groupby("region").size().eq(7).all()
    assert forecasts.lower_80.le(forecasts.forecast_cases).all()
    assert forecasts.upper_80.ge(forecasts.forecast_cases).all()
    panel.to_csv(args.output / "daily_trends.csv", index=False)
    forecasts.to_csv(args.output / "seven_day_forecasts.csv", index=False)
    backtest.to_csv(args.output / "forecast_backtest.csv", index=False)
    scores.to_csv(args.output / "validation_metrics.csv", index=False)
    build_report(panel, forecasts, scores, args.output)
    print(f"Analyzed {len(panel):,} region-days and generated {len(forecasts)} forecasts.")


if __name__ == "__main__":
    main()
