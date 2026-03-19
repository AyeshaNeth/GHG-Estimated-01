# Auto-converted from notebook

# ========= GHG emissions: totals + per-class breakdown (rows) =========
# Input:  vehicle_counts_all.csv  (two directions as rows, hourly counts)
# Output:
#   /kaggle/working/emissions_by_interval.csv  (totals, both directions combined)
#   /kaggle/working/emissions_by_class.csv     (one row per vehicle class, combined directions)

import pandas as pd
from pathlib import Path

# ---------- CONFIG ----------
COUNTS_CSV          = "/kaggle/input/new-vc-we-nf/normal flow vehicle count_weekend.csv"
OUT_CSV_TOTAL       = "/kaggle/working/emissions_by_interval.csv"
OUT_CSV_BY_CLASS    = "/kaggle/working/emissions_by_class.csv"

# Segment & model params
ROAD_LENGTH_KM = 0.048
R_VALUE        = 1.87

# Weekly/monthly scaling (per-interval)
WEEKDAY_DAYS_PER_WEEK  = 5
WEEKEND_DAYS_PER_WEEK  = 2
WEEKDAY_DAYS_PER_MONTH = 21    # adjust to your calendar if needed
WEEKEND_DAYS_PER_MONTH = 9

# Emission factors (kgCO2e per km unless noted)
EF = {
    "Car":       {"petrol": 0.17726, "diesel": 0.16807, "unit": "km"},
    "Van":       {"petrol": 0.21709, "diesel": 0.18832, "unit": "km"},
    "Lorry":     {"diesel": 0.64802, "unit": "km"},
    "Motorbike": {"petrol": 0.11367, "unit": "km"},
    "Threewheel":{"petrol": 0.12238, "unit": "km"},
    "Bus":       {"diesel": 0.02717, "unit": "passenger.km"},  # per passenger·km
}

# Fuel assumptions (edit if your fleet mix differs)
FUEL_BY_CLASS = {
    "Car": "petrol",
    "Van": "petrol",
    "Lorry": "diesel",
    "Motorbike": "petrol",
    "Threewheel": "petrol",
    "Bus": "diesel"
}
BUS_AVG_OCCUPANCY = 40  # converts bus EF (passenger·km) -> vehicle·km

veh_cols = ["Motorbike","Threewheel","Car","Lorry","Bus","Van"]

# ---------- LOAD ----------
counts = pd.read_csv(COUNTS_CSV)
need_cols = ["Flow Direction","Time Interval","Day Category"] + veh_cols + ["Total Vehicle Count"]
missing = [c for c in need_cols if c not in counts.columns]
if missing:
    raise ValueError(f"Input CSV is missing columns: {missing}")

# ---------- COMBINE BOTH DIRECTIONS ----------
grouped = (counts
           .groupby(["Time Interval","Day Category"], as_index=False)[veh_cols + ["Total Vehicle Count"]]
           .sum())

# ---------- EF lookup (kgCO2e per vehicle·km) ----------
def per_vehicle_ef_kg_per_km(vtype: str) -> float:
    spec = EF.get(vtype, {})
    unit = spec.get("unit", "km")
    fuel = FUEL_BY_CLASS.get(vtype, next((k for k in spec.keys() if k != "unit"), None))
    base = float(spec.get(fuel, 0.0))
    if unit == "km":
        return base
    if unit == "passenger.km":
        return base * BUS_AVG_OCCUPANCY
    return base

EF_PER_VEHICLE = {v: per_vehicle_ef_kg_per_km(v) for v in veh_cols}

def weekly_scale(day_category: str) -> int:
    return WEEKDAY_DAYS_PER_WEEK if str(day_category).strip().lower()=="weekday" else WEEKEND_DAYS_PER_WEEK

def monthly_scale(day_category: str) -> int:
    return WEEKDAY_DAYS_PER_MONTH if str(day_category).strip().lower()=="weekday" else WEEKEND_DAYS_PER_MONTH

# ---------- TOTALS TABLE (unchanged behavior) ----------
def hourly_emission_total(row) -> float:
    return sum(float(row[v]) * EF_PER_VEHICLE[v] * ROAD_LENGTH_KM * R_VALUE for v in veh_cols)

tot = grouped.copy()
tot["Road Length (km)"] = ROAD_LENGTH_KM
tot["R"] = R_VALUE
tot["Total Vehicle Count (combined)"] = tot["Total Vehicle Count"]
tot["Total Emission Hourly (kgCO2e)"]  = tot.apply(hourly_emission_total, axis=1)
tot["Total Emission Weekly (kgCO2e)"]  = tot["Total Emission Hourly (kgCO2e)"] * tot["Day Category"].apply(weekly_scale)
tot["Total Emission Monthly (kgCO2e)"] = tot["Total Emission Hourly (kgCO2e)"] * tot["Day Category"].apply(monthly_scale)
tot = tot[[
    "Time Interval","Day Category","Road Length (km)","R",
    "Motorbike","Threewheel","Car","Lorry","Bus","Van",
    "Total Vehicle Count (combined)",
    "Total Emission Hourly (kgCO2e)",
    "Total Emission Weekly (kgCO2e)",
    "Total Emission Monthly (kgCO2e)"
]]

# ---------- PER-CLASS BREAKDOWN (each class = new row) ----------
long_counts = grouped.melt(
    id_vars=["Time Interval","Day Category"],
    value_vars=veh_cols,
    var_name="Vehicle Type",
    value_name="Count (combined)"
)

# Map EF & fuel, then compute emissions per class
long_counts["EF (kgCO2e per vehicle·km)"] = long_counts["Vehicle Type"].map(EF_PER_VEHICLE)
long_counts["Fuel"] = long_counts["Vehicle Type"].map(FUEL_BY_CLASS)
long_counts["Road Length (km)"] = ROAD_LENGTH_KM
long_counts["R"] = R_VALUE

# Emissions per class
long_counts["Emission Hourly (kgCO2e)"]  = (
    long_counts["Count (combined)"] * long_counts["EF (kgCO2e per vehicle·km)"] * ROAD_LENGTH_KM * R_VALUE
)
long_counts["Emission Weekly (kgCO2e)"]  = long_counts.apply(
    lambda r: r["Emission Hourly (kgCO2e)"] * weekly_scale(r["Day Category"]), axis=1
)
long_counts["Emission Monthly (kgCO2e)"] = long_counts.apply(
    lambda r: r["Emission Hourly (kgCO2e)"] * monthly_scale(r["Day Category"]), axis=1
)

# Neat column order
by_class = long_counts[[
    "Time Interval","Day Category","Vehicle Type","Fuel",
    "Road Length (km)","R",
    "Count (combined)",
    "EF (kgCO2e per vehicle·km)",
    "Emission Hourly (kgCO2e)",
    "Emission Weekly (kgCO2e)",
    "Emission Monthly (kgCO2e)"
]].sort_values(["Time Interval","Day Category","Vehicle Type"]).reset_index(drop=True)

# ---------- SAVE ----------
Path(OUT_CSV_TOTAL).parent.mkdir(parents=True, exist_ok=True)
tot.to_csv(OUT_CSV_TOTAL, index=False)
by_class.to_csv(OUT_CSV_BY_CLASS, index=False)

print(f"Saved totals   -> {OUT_CSV_TOTAL}")
print(f"Saved per-class-> {OUT_CSV_BY_CLASS}")

tot, by_class.head(12)  # show both tables in notebook
