# Energy Demand Forecasting for Smart Grid Sustainability

How accurately can tomorrow's US electricity demand be forecast with public data, and how do statistical and machine-learning models compare with the forecasts grid operators publish?

This started as the SP25BUAN690AB Applied Analytics Practicum project at Sacred Heart University (Spring 2025). The analysis has since been reworked. The original averaged demand across utilities instead of summing it, scored Prophet against the wrong dates, ran its LIME explanation on random numbers, compared a one-day-ahead XGBoost with a 30-day-ahead SARIMA, and used a hand-typed table of monthly "weather" labels. The original notebook is kept in `original/` for reference.

## Results

Day-ahead forecasts of daily US Lower 48 demand, in a rolling backtest over 2022, 2023 and 2024. Each year is forecast by models trained only on earlier years, using the **weather forecasts actually issued a day ahead**. All models are scored on the same 1,067 days.

A real forecaster's information falls between two settings, so both are shown. **B** assumes all of yesterday's demand is known (slightly optimistic). **C** assumes demand is only known up to two days before (slightly strict).

| Model | MAPE, B | MAPE, C | MAE, C (GWh/day) |
|---|---|---|---|
| Grid operators' own day-ahead forecasts | **0.74%** | **0.74%** | 84 |
| **Ensemble (SARIMAX + XGBoost)** | **1.10%** | **1.38%** | 157 |
| SARIMAX (regression with weekly seasonal ARIMA errors) | 1.19% | 1.48% | 167 |
| XGBoost (predicts the ratio to the latest known day) | 1.17% | 1.57% | 179 |
| Prophet | 2.42% | 2.42% | 274 |
| Yesterday's demand | 2.89% | — | — |
| Same day last week | 4.93% | 4.93% | 563 |

With perfect weather knowledge, the ensemble scores 0.96%.

## Key findings

- **The ensemble is the best model built here, and the difference is statistically real.** It beats SARIMAX and XGBoost in both settings (Diebold–Mariano p ≤ 0.001) and ranks first in every test year. It cuts the seasonal-naive error by 72–78%, from about 23 GW to 5–7 GW of average daily miss.
- **The grid operators forecast clearly better**, with roughly half to two-thirds of the ensemble's error, significant in every year. They forecast hourly, with live data and professional weather forecasts. An earlier version of this analysis gave the models perfect weather and all of yesterday's demand, and that made the gap look much smaller than it is.
- **Weather forecasts must be bias-corrected.** The archived forecasts ran about 1.8 °F warm in 2022–2023. Used uncorrected, they raise the ensemble's error from 1.10% to 1.68%. A 30-day trailing correction that uses only information available at forecast time fixes it.
- **Temperature drives demand in a U shape**, lowest around 55–60 °F. Weekends run 4–5% lower, and New Year's Day and Thanksgiving about 10% lower.
- **Prophet is the weakest real model** because it ignores recent demand.
- **By region (2024)**, the same XGBoost setup beat the operators in CAL, NY and MIDW and lost in seven others.

## Method

1. **Demand (`prepare_data.py`):** sum hourly EIA-930 demand for 55 balancing authorities into daily GWh for each of the 13 EIA regions. Days with a few missing hours are scaled up from the hours reported, and fully missing days are interpolated.
2. **Weather:** 54 cities, 2–6 per region, weighted by approximate metro population. **Observed** daily temperatures train the models. The **day-ahead forecasts** (Open-Meteo's archive of earlier model runs, available from March 2021) are what the models forecast with, after a trailing bias correction. Degree days use a 65 °F base.
3. **Operator benchmark:** each authority's published day-ahead forecast is compared with its own reported demand. Seven authorities whose forecasts were off by more than 10% on average in 2020–2021 are left out, because that is a reporting mismatch, not skill. All models are scored only on days where the benchmark covers at least 90% of demand and archived weather forecasts exist.
4. **Models:**
   - naive baselines;
   - SARIMAX with degree days, their squares and holiday flags (order chosen by AIC);
   - Prophet with US holidays and degree-day regressors;
   - XGBoost on calendar, recent demand and weather features, predicting the ratio to the latest known day (depth and trees chosen on the last training year);
   - a 50/50 SARIMAX + XGBoost ensemble.
5. **Evaluation:** a rolling backtest over 2022–2024 with all settings chosen inside each fold, three information settings, Diebold–Mariano significance tests, TreeSHAP feature contributions, and per-region models.

## Files

| File | Contents |
|---|---|
| `energy_demand_forecasting.ipynb` | The analysis: data, weather-forecast accuracy, exploration, backtest, significance tests, feature contributions, regional results, conclusions |
| `prepare_data.py` | Builds the files in `data/` from the raw EIA-930 files, the holiday files and the Open-Meteo APIs |
| `requirements.txt` | Exact package versions the results were produced with |
| `data/daily_demand.csv` | Daily demand and operator forecast per region, 2020–2024 |
| `data/daily_weather.csv` | Observed (2020–2024) and day-ahead forecast (from March 2021) temperatures and degree days per region |
| `data/weather_cities.csv` | The 54 weather cities, their regions and population weights |
| `data/holidays.csv` | The 11 US federal holidays, 2020–2024 |
| `data/operator_forecast_excluded.csv` | The 7 balancing authorities left out of the operator benchmark, with their bias |
| `data/raw/holidays/` | Raw holiday files from the original project |
| `original/` | The original course notebook and its placeholder weather table, kept for comparison |

## How to run

Requires Python 3.10 or later. The published results were produced with Python 3.14 and the versions in `requirements.txt`.

```bash
pip install -r requirements.txt
jupyter notebook energy_demand_forecasting.ipynb
```

The notebook reads only the small files in `data/` and runs in about 4 minutes. On macOS, xgboost also needs OpenMP: `brew install libomp`.

To rebuild `data/` from scratch, download the EIA-930 "Balance" six-month files for 2020–2024 from the [EIA-930 data page](https://www.eia.gov/electricity/gridmonitor/) into `data/raw/eia930/` (about 415 MB, not committed), then run:

```bash
python prepare_data.py                 # also downloads weather from Open-Meteo (about 15 minutes)
python prepare_data.py --skip-weather  # reuse data/daily_weather.csv
```

## Limitations

- Open-Meteo's forecast archive is a blend of public weather models, not necessarily what operators used. It has a gap from 30 December 2023 to 18 January 2024, so the January 2024 cold snap isn't scored. The bias correction is deliberately simple.
- 2–6 cities per region is still an approximation, especially for large regions such as NW (Seattle to Denver and Las Vegas).
- Daily totals, not hourly. The hour of peak demand matters most to grid operators.
- There are no prediction intervals, although reserves are sized on forecast uncertainty.
- The operator benchmark is a sum of individual authorities' forecasts, not an official US-wide forecast.

## Data sources and licences

- **Electricity demand and operator forecasts:** U.S. Energy Information Administration, [Hourly Electric Grid Monitor (EIA-930)](https://www.eia.gov/electricity/gridmonitor/). EIA data is in the public domain.
- **Weather:** [Open-Meteo](https://open-meteo.com), Historical Weather API and Previous Model Runs API, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Weather data by Open-Meteo.com.
- **Holidays:** US federal holiday list provided with the original course project.

## Author

Thamson Antony Arockiasamy, MS in Business Analytics, Sacred Heart University. Instructor: Dr. Qi Deng.
