"""Shared data preparation for the Sustainable Travel app."""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent  # the three Excel files sit at the repo root
SOLO_G_PER_MILE = {"Petrol Car": 268, "Electric Car": 88}      # Emissions dataset, solo travel
MODE_G_PER_MILE = {"Train": 57, "Bus": 44, "Walk": 0}           # per passenger-mile
CONG_KEY = {"Electric Car": "Electric vehicle", "Petrol Car": "Petrol car", "Bus": "Bus", "Train": "Train"}
WEATHER_KEY = {"Rain": "Rain", "Cloudy": "Cloudy", "Sunny": "Sun"}


def load_raw():
    j = pd.read_excel(DATA / "Festival_journeys dataset.xlsx")
    j.columns = j.columns.str.strip().str.replace("﻿", "")
    em = pd.read_excel(DATA / "Emissions dataset.xlsx")
    cx = pd.ExcelFile(DATA / "Congestion Factor dataset.xlsx")
    cong = {s: pd.read_excel(cx, sheet_name=s) for s in cx.sheet_names}
    return j, em, cong


def congestion_tables(cong):
    base = cong["Base"].rename(columns={"Unnamed: 0": "mode"}).set_index("mode")
    weather = cong["Weather"].rename(columns={"Unnamed: 0": "mode"}).set_index("mode")
    carpool = (cong["Carpooling"].rename(columns={"Unnamed: 0": "group"}).dropna(subset=["group"])
               .set_index("group")["Congestion Factor"])
    carpool.index = carpool.index.str.strip()
    day = cong["Day of the Week"].rename(columns={"Unnamed: 0": "day"}).set_index("day")["Congestion Factor"]
    day.index = day.index.str.strip()
    base.index = base.index.str.strip()
    weather.index = weather.index.str.strip()
    return base, weather, carpool, day


def occupants(mode, carpool_value):
    if mode in SOLO_G_PER_MILE:
        return 1 if pd.isna(carpool_value) else int(carpool_value)
    return 1


def g_per_mile(mode, occ):
    if mode in SOLO_G_PER_MILE:
        return SOLO_G_PER_MILE[mode] / max(occ, 1)
    return MODE_G_PER_MILE.get(mode, np.nan)


def adjusted_time(mode, base_time, peak, weather, day, occ, tables):
    base, wt, cp, dy = tables
    if mode not in CONG_KEY:
        return base_time
    key = CONG_KEY[mode]
    peak_mult = base.loc[key, "Peak time"] if peak == "Peak" else base.loc[key, "Non-peak"]
    w = wt.loc[key, WEATHER_KEY.get(weather, "Sun")] if weather in WEATHER_KEY else 0
    c = 0.0
    if mode in SOLO_G_PER_MILE and occ >= 2:
        c = cp.get(f"{min(occ, 4)} passengers", 0.0)
    d = dy.get(day, 0.0)
    return base_time * peak_mult * (1 + w + c + d)


def prepare():
    j, em, cong = load_raw()
    tables = congestion_tables(cong)
    log = [("Raw journeys", len(j))]
    j = j.dropna(subset=["Mode of Transport"])
    log.append(("Missing mode of transport removed", len(j)))
    j = j[j["Distance"] > 0]
    log.append(("Missing or negative distances removed", len(j)))
    j = j[j["Mode of Transport"] != "Walk"]
    log.append(("Implausible walking journey removed (76 miles)", len(j)))
    j = j.dropna(subset=["Travel Time", "Peak/NoPeak", "Weather", "Day"])
    log.append(("Missing travel time / context removed", len(j)))
    j = j.copy()
    j["Origin"] = j["Origin"].fillna("Unknown")
    j["Age Group"] = j["Age Group"].fillna("Unknown")
    j["Occupants"] = [occupants(m, c) for m, c in zip(j["Mode of Transport"], j["Carpooling"])]
    j["Car Sharing"] = np.where(j["Mode of Transport"].isin(SOLO_G_PER_MILE),
                                np.where(j["Occupants"] >= 2, "Shared", "Solo"), "n/a")
    j["g CO2 per mile"] = [g_per_mile(m, o) for m, o in zip(j["Mode of Transport"], j["Occupants"])]
    j["CO2 kg"] = j["Distance"] * j["g CO2 per mile"] / 1000
    j["Adjusted Time (h)"] = [adjusted_time(m, t, p, w, d, o, tables) for m, t, p, w, d, o in
                              zip(j["Mode of Transport"], j["Travel Time"], j["Peak/NoPeak"], j["Weather"],
                                  j["Day"], j["Occupants"])]
    j["Mode detail"] = np.where(j["Car Sharing"] == "n/a", j["Mode of Transport"],
                                j["Mode of Transport"] + " (" + j["Car Sharing"] + ")")
    return j.reset_index(drop=True), em, cong, tables, log
