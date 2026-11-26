"""Build the daily datasets used by energy_demand_forecasting.ipynb.

Inputs (not committed, see README for download links):
    data/raw/eia930/EIA930_BALANCE_*.csv    EIA-930 hourly balancing-authority data
    data/raw/holidays/public_holidays_*.csv  US federal holidays (plus a few state observances)

Outputs (committed, small):
    data/daily_demand.csv                 demand and operator forecast, one row per region per day
    data/daily_weather.csv                observed and day-ahead forecast temperatures, per region per day
    data/weather_cities.csv               the cities and population weights behind each region's weather
    data/operator_forecast_excluded.csv   balancing authorities left out of the operator benchmark
    data/holidays.csv                     the 11 federal holidays

Run from this folder:  python prepare_data.py
Add --skip-weather to reuse an existing data/daily_weather.csv instead of downloading.

Weather data: Open-Meteo (https://open-meteo.com), licensed CC BY 4.0.
"""

import glob
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA = Path("data")
RAW = DATA / "raw"

# Large load centres in each EIA-930 region, weighted by approximate 2020 metro
# population (millions). Each region's temperature is the weighted average.
REGION_CITIES = {
    "CAL": [("Los Angeles", 34.05, -118.24, 13.2), ("San Francisco", 37.77, -122.42, 4.75),
            ("San Diego", 32.72, -117.16, 3.3), ("Sacramento", 38.58, -121.49, 2.4)],
    "CAR": [("Charlotte", 35.23, -80.84, 2.66), ("Raleigh", 35.78, -78.64, 1.41),
            ("Columbia", 34.00, -81.03, 0.83)],
    "CENT": [("Kansas City", 39.10, -94.58, 2.19), ("Oklahoma City", 35.47, -97.52, 1.43),
             ("Tulsa", 36.15, -95.99, 1.02), ("Omaha", 41.26, -95.94, 0.97), ("Wichita", 37.69, -97.34, 0.65)],
    "FLA": [("Miami", 25.76, -80.19, 6.14), ("Tampa", 27.95, -82.46, 3.18),
            ("Orlando", 28.54, -81.38, 2.67), ("Jacksonville", 30.33, -81.66, 1.6)],
    "MIDA": [("Chicago", 41.88, -87.63, 9.6), ("Washington", 38.91, -77.04, 6.39),
             ("Philadelphia", 39.95, -75.17, 6.25), ("Baltimore", 39.29, -76.61, 2.84),
             ("Pittsburgh", 40.44, -80.00, 2.37), ("Columbus", 39.96, -83.00, 2.14)],
    "MIDW": [("Detroit", 42.33, -83.05, 4.39), ("Minneapolis", 44.98, -93.27, 3.69),
             ("St. Louis", 38.63, -90.20, 2.82), ("Indianapolis", 39.77, -86.16, 2.11),
             ("Milwaukee", 43.04, -87.91, 1.57), ("New Orleans", 29.95, -90.07, 1.27)],
    "NE": [("Boston", 42.36, -71.06, 4.94), ("Providence", 41.82, -71.41, 1.68), ("Hartford", 41.77, -72.67, 1.21)],
    "NW": [("Seattle", 47.61, -122.33, 4.02), ("Denver", 39.74, -104.99, 2.96), ("Portland", 45.52, -122.68, 2.51),
           ("Las Vegas", 36.17, -115.14, 2.27), ("Salt Lake City", 40.76, -111.89, 1.26), ("Boise", 43.62, -116.20, 0.76)],
    "NY": [("New York", 40.71, -74.01, 13.0), ("Buffalo", 42.89, -78.88, 1.17), ("Albany", 42.65, -73.76, 0.9)],
    "SE": [("Atlanta", 33.75, -84.39, 6.09), ("Birmingham", 33.52, -86.80, 1.12)],
    "SW": [("Phoenix", 33.45, -112.07, 4.85), ("Tucson", 32.22, -110.97, 1.04),
           ("Albuquerque", 35.08, -106.65, 0.92), ("El Paso", 31.76, -106.49, 0.87)],
    "TEN": [("Nashville", 36.16, -86.78, 1.99), ("Memphis", 35.15, -90.05, 1.34),
            ("Knoxville", 35.96, -83.92, 0.88), ("Chattanooga", 35.05, -85.31, 0.56)],
    "TEX": [("Dallas", 32.78, -96.80, 7.64), ("Houston", 29.76, -95.37, 7.12),
            ("San Antonio", 29.42, -98.49, 2.56), ("Austin", 30.27, -97.74, 2.28)],
}
BASE_TEMP_F = 65.0  # standard base for heating / cooling degree days
FORECAST_START = "2021-03-24"  # first full day in Open-Meteo's archive of day-ahead forecasts

# Some BAs publish a "demand forecast" that is persistently far from their own
# reported demand (e.g. FPC runs about 22% low every year). That is a reporting
# mismatch, not forecasting skill, so those BAs are left out of the operator
# benchmark. The rule uses 2020-2021 only, before the first backtest year.
BENCHMARK_RULE_END = "2021-12-31"
BENCHMARK_MAX_BIAS = 0.10

COLS = [
    "Balancing Authority",
    "Region",
    "Data Date",
    "Hour Number",
    "Demand (MW) (Adjusted)",
    "Demand Forecast (MW)",
]


# ----------------------------------------------------------------------------- demand

def load_eia() -> pd.DataFrame:
    files = sorted(glob.glob(str(RAW / "eia930" / "EIA930_BALANCE_*.csv")))
    if not files:
        sys.exit("No EIA-930 files found in data/raw/eia930/. See README for the download link.")
    frames = [pd.read_csv(f, usecols=COLS, thousands=",", low_memory=False) for f in files]
    eia = pd.concat(frames, ignore_index=True)
    eia["Data Date"] = pd.to_datetime(eia["Data Date"])
    for c in ["Demand (MW) (Adjusted)", "Demand Forecast (MW)"]:
        eia[c] = pd.to_numeric(eia[c], errors="coerce")
    print(f"Read {len(files)} files, {len(eia):,} BA-hours")
    return eia


def ba_daily(eia: pd.DataFrame) -> pd.DataFrame:
    """Daily energy (MWh) per balancing authority, with gaps repaired.

    - Generation-only BAs (no demand at all) are dropped.
    - A day with some hours missing is scaled up: mean of the reported hours
      x number of hours in that day (23 or 25 on DST changeovers).
    - A day with no hours reported, inside the BA's active period, is filled
      by linear interpolation of that BA's daily series.
    """
    eia = eia.copy()
    eia["both"] = eia["Demand (MW) (Adjusted)"].notna() & eia["Demand Forecast (MW)"].notna()

    rule = eia[eia["both"] & (eia["Data Date"] <= BENCHMARK_RULE_END)]
    totals = rule.groupby(["Balancing Authority", "Region"])[["Demand Forecast (MW)", "Demand (MW) (Adjusted)"]].sum()
    bias = (totals["Demand Forecast (MW)"] / totals["Demand (MW) (Adjusted)"] - 1).rename("forecast_bias_2020_2021")
    excluded = bias[bias.abs() > BENCHMARK_MAX_BIAS].round(3).reset_index()
    excluded.to_csv(DATA / "operator_forecast_excluded.csv", index=False)
    print(f"Excluded from operator benchmark (|bias| > {BENCHMARK_MAX_BIAS:.0%} in 2020-2021):")
    print(excluded.to_string(index=False))
    eia.loc[eia["Balancing Authority"].isin(excluded["Balancing Authority"]), "both"] = False

    eia["demand_matched"] = eia["Demand (MW) (Adjusted)"].where(eia["both"])
    eia["forecast_matched"] = eia["Demand Forecast (MW)"].where(eia["both"])

    g = eia.groupby(["Balancing Authority", "Region", "Data Date"])
    day = g.agg(
        hours=("Hour Number", "size"),
        reported=("Demand (MW) (Adjusted)", "count"),
        mean_mw=("Demand (MW) (Adjusted)", "mean"),
        demand_matched=("demand_matched", "sum"),
        forecast_matched=("forecast_matched", "sum"),
    ).reset_index()

    active = day[day["reported"] > 0]
    spans = active.groupby("Balancing Authority")["Data Date"].agg(["min", "max"])
    day = day.merge(spans, left_on="Balancing Authority", right_index=True)
    day = day[(day["Data Date"] >= day["min"]) & (day["Data Date"] <= day["max"])]

    day["demand_mwh"] = day["mean_mw"] * day["hours"]
    n_partial = int(((day["reported"] > 0) & (day["reported"] < day["hours"])).sum())
    n_empty = int((day["reported"] == 0).sum())

    day = day.sort_values(["Balancing Authority", "Data Date"])
    day["demand_mwh"] = day.groupby("Balancing Authority")["demand_mwh"].transform(
        lambda s: s.interpolate(limit_area="inside")
    )
    print(
        f"{day['Balancing Authority'].nunique()} BAs with demand; "
        f"{n_partial} partial BA-days scaled, {n_empty} empty BA-days interpolated"
    )
    return day


def build_demand(day: pd.DataFrame) -> pd.DataFrame:
    regional = (
        day.groupby(["Data Date", "Region"])
        .agg(
            demand_gwh=("demand_mwh", "sum"),
            matched_actual_gwh=("demand_matched", "sum"),
            eia_forecast_gwh=("forecast_matched", "sum"),
            n_bas=("Balancing Authority", "nunique"),
        )
        .reset_index()
        .rename(columns={"Data Date": "date", "Region": "region"})
    )
    for c in ["demand_gwh", "matched_actual_gwh", "eia_forecast_gwh"]:
        regional[c] = (regional[c] / 1000).round(3)
    return regional.sort_values(["date", "region"])


# ----------------------------------------------------------------------------- weather

def _get(url: str, params: dict) -> list:
    """GET with retries; Open-Meteo returns a list when several locations are requested."""
    for attempt in range(5):
        try:
            r = requests.get(url, params=params, timeout=300)
            if r.status_code == 429:
                raise requests.HTTPError("rate limited")
            r.raise_for_status()
            out = r.json()
            return out if isinstance(out, list) else [out]
        except (requests.RequestException, ValueError) as err:
            wait = 30 * (attempt + 1)
            print(f"    retry in {wait}s ({err})")
            time.sleep(wait)
    raise RuntimeError(f"Open-Meteo request failed: {url}")


def _city_frame() -> pd.DataFrame:
    rows = [(r, c, lat, lon, w) for r, cities in REGION_CITIES.items() for c, lat, lon, w in cities]
    return pd.DataFrame(rows, columns=["region", "city", "lat", "lon", "weight"])


def fetch_observed(cities: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Daily observed (reanalysis) mean / max / min temperature per city."""
    out = []
    for region, grp in cities.groupby("region"):
        res = _get(
            "https://archive-api.open-meteo.com/v1/archive",
            {
                "latitude": ",".join(map(str, grp["lat"])),
                "longitude": ",".join(map(str, grp["lon"])),
                "start_date": start,
                "end_date": end,
                "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min",
                "temperature_unit": "fahrenheit",
                "timezone": "auto",
            },
        )
        for city, r in zip(grp["city"], res):
            d = pd.DataFrame(r["daily"]).rename(columns={
                "time": "date", "temperature_2m_mean": "tmean_f",
                "temperature_2m_max": "tmax_f", "temperature_2m_min": "tmin_f"})
            d["city"] = city
            out.append(d)
        print(f"  observed: {region} ({len(grp)} cities)")
        time.sleep(2)
    return pd.concat(out, ignore_index=True)


def fetch_forecast(cities: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Daily mean / max / min of the hourly temperature forecast issued one day ahead.

    Uses Open-Meteo's archive of previous model runs: `temperature_2m_previous_day1`
    is the value forecast about 24 hours earlier. Hours missing from that archive
    are filled from the two-day-ahead forecast, which was also available in time.
    """
    out = []
    years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
    for region, grp in cities.groupby("region"):
        for year in years:
            s = max(pd.Timestamp(start), pd.Timestamp(f"{year}-01-01")).strftime("%Y-%m-%d")
            e = min(pd.Timestamp(end), pd.Timestamp(f"{year}-12-31")).strftime("%Y-%m-%d")
            res = _get(
                "https://previous-runs-api.open-meteo.com/v1/forecast",
                {
                    "latitude": ",".join(map(str, grp["lat"])),
                    "longitude": ",".join(map(str, grp["lon"])),
                    "start_date": s,
                    "end_date": e,
                    "hourly": "temperature_2m_previous_day1,temperature_2m_previous_day2",
                    "temperature_unit": "fahrenheit",
                    "timezone": "auto",
                },
            )
            for city, r in zip(grp["city"], res):
                h = pd.DataFrame(r["hourly"])
                h["temp"] = h["temperature_2m_previous_day1"].fillna(h["temperature_2m_previous_day2"])
                h["date"] = pd.to_datetime(h["time"]).dt.strftime("%Y-%m-%d")
                d = h.groupby("date")["temp"].agg(tmean_f="mean", tmax_f="max", tmin_f="min", hours="count").reset_index()
                d.loc[d["hours"] < 18, ["tmean_f", "tmax_f", "tmin_f"]] = np.nan  # too few hours to trust
                d["city"] = city
                out.append(d.drop(columns="hours"))
            time.sleep(2)
        print(f"  forecast: {region} ({len(grp)} cities)")
    return pd.concat(out, ignore_index=True)


def regional_weather(city_days: pd.DataFrame, cities: pd.DataFrame, source: str) -> pd.DataFrame:
    """Population-weighted regional temperatures and degree days.

    Degree days are computed per city and then averaged, so a hot city and a
    cool city do not cancel out the way averaging temperatures first would.
    """
    d = city_days.merge(cities[["city", "region", "weight"]], on="city")
    d["hdd"] = np.maximum(0, BASE_TEMP_F - d["tmean_f"])
    d["cdd"] = np.maximum(0, d["tmean_f"] - BASE_TEMP_F)
    value_cols = ["tmean_f", "tmax_f", "tmin_f", "hdd", "cdd"]
    d = d.dropna(subset=value_cols)
    w = d[value_cols].mul(d["weight"], axis=0)
    w[["region", "date"]] = d[["region", "date"]]
    w["weight"] = d["weight"]
    g = w.groupby(["region", "date"]).sum()
    reg = g[value_cols].div(g["weight"], axis=0).round(2).reset_index()
    reg.insert(2, "source", source)
    return reg


def build_weather(start: str, end: str) -> pd.DataFrame:
    cities = _city_frame()
    cities.to_csv(DATA / "weather_cities.csv", index=False)
    observed = regional_weather(fetch_observed(cities, start, end), cities, "observed")
    forecast = regional_weather(fetch_forecast(cities, FORECAST_START, end), cities, "forecast")
    n_days = pd.date_range(FORECAST_START, end).size * len(REGION_CITIES)
    print(f"Forecast coverage: {len(forecast):,} of {n_days:,} region-days")
    return pd.concat([observed, forecast], ignore_index=True).sort_values(["source", "date", "region"])


# ----------------------------------------------------------------------------- holidays

def build_holidays() -> pd.DataFrame:
    files = sorted(glob.glob(str(RAW / "holidays" / "public_holidays_*.csv")))
    h = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    h["date"] = pd.to_datetime(h["date"])
    # The raw files also list state observances (Lincoln's Birthday, Truman Day,
    # Good Friday); keep only the 11 federal holidays.
    non_federal = {"Lincoln's Birthday", "Truman Day", "Good Friday"}
    h = h[~h["holiday_name"].isin(non_federal)]
    h["holiday_name"] = h["holiday_name"].replace({"Labour Day": "Labor Day"})
    return h.drop_duplicates("date").sort_values("date")


def main() -> None:
    demand = build_demand(ba_daily(load_eia()))
    demand.to_csv(DATA / "daily_demand.csv", index=False, date_format="%Y-%m-%d")
    print(f"Wrote data/daily_demand.csv ({len(demand):,} rows)")

    build_holidays().to_csv(DATA / "holidays.csv", index=False, date_format="%Y-%m-%d")
    print("Wrote data/holidays.csv")

    if "--skip-weather" in sys.argv and (DATA / "daily_weather.csv").exists():
        print("Kept existing data/daily_weather.csv")
        return
    start, end = demand["date"].min().strftime("%Y-%m-%d"), demand["date"].max().strftime("%Y-%m-%d")
    weather = build_weather(start, end)
    weather.to_csv(DATA / "daily_weather.csv", index=False)
    print(f"Wrote data/daily_weather.csv ({len(weather):,} rows)")


if __name__ == "__main__":
    main()
