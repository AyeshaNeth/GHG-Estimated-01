# Auto-converted from notebook (CLEANED FOR APP USE)

# ================= Stop-and-Go emissions (target-calibrated buses + daily class totals) =================
# Exposes: compute_emissions_stopgo_from_counts(counts_df, day_category)
# counts_df schema (from Tab 1): interval, direction, vehicle_class, count

import pandas as pd
from math import floor, ceil

# ---------------------------------------------------------------------------------
# CONSTANTS (same as your notebook)
# ---------------------------------------------------------------------------------
# Button presses per hour (keys match your interval labels)
BUTTON_PRESSES = {
    "Weekend": {
        "7.00 am - 8.00 am": 89, "12.45 pm -1.45 pm": 72, "5.00 pm - 6.00 pm": 121,
        "07:00 - 08:00": 89,    "12:45 - 13:45": 72,     "17:00 - 18:00": 121,
        "07:00–08:00": 89,      "12:45–13:45": 72,       "17:00–18:00": 121,
    },
    "Weekday": {
        "7.00 am - 8.00 am": 131,"12.45 pm -1.45 pm": 98, "5.00 pm - 6.00 pm": 133,
        "07:00 - 08:00": 131,    "12:45 - 13:45": 98,     "17:00 - 18:00": 133,
        "07:00–08:00": 131,      "12:45–13:45": 98,       "17:00–18:00": 133,
    },
}

# Queue per stop (both directions combined) — emissions scale linearly with this
QUEUE_TARGET = {"Weekend": 9, "Weekday": 12}

# Per-stop class mixes (cycled across stops; scaled to QUEUE_TARGET exactly)
STOP_PROFILES = {
    "Weekend": [
        {"Car": 4, "Threewheel": 2, "Motorbike": 3},                                   # sum=7
        {"Car": 4, "Threewheel": 2, "Motorbike": 3, "Lorry": 1, "Van": 1},             # sum=8 → scaled to 7
    ],
    "Weekday": [
        {"Motorbike": 4, "Threewheel": 3, "Car": 3, "Lorry": 1, "Van": 1},             # sum=13 → scaled to 11
    ],
}

# Geometry & EF
L_TOTAL = 0.048  # km (48 m)
R_VALUE = 1.87
EF = {
    "Car":       {"petrol": 0.17726, "diesel": 0.16807, "unit": "km"},
    "Van":       {"petrol": 0.21709, "diesel": 0.18832, "unit": "km"},
    "Lorry":     {"diesel": 0.64802, "unit": "km"},
    "Motorbike": {"petrol": 0.11367, "unit": "km"},
    "Threewheel":{"petrol": 0.12238, "unit": "km"},
    "Bus":       {"diesel": 0.02717, "unit": "passenger.km"},  # per passenger·km
}
FUEL_BY_CLASS = {"Car":"petrol","Van":"petrol","Lorry":"diesel","Motorbike":"petrol","Threewheel":"petrol","Bus":"diesel"}
BUS_AVG_OCCUPANCY = 40  # converts bus EF (passenger·km) -> vehicle·km

# How many buses when a "bus event" happens? (1 per side -> 2 total, both directions)
BUSES_PER_EVENT_BOTH_DIRS = 2
# Keep queue size fixed when adding buses? If True, we remove from these classes first:
REPLACE_TO_KEEP_TARGET = True
REPLACE_ORDER = ["Car", "Van", "Lorry", "Threewheel", "Motorbike"]

veh_cols = ["Motorbike","Threewheel","Car","Lorry","Bus","Van"]

# If true, proportionally cap S&G totals by observed throughput
CAP_TO_OBSERVED = True

# ---------------------------------------------------------------------------------
# HELPERS (same as notebook)
# ---------------------------------------------------------------------------------
def ef_per_vehicle_km(vtype: str) -> float:
    """EF in kg CO2e per vehicle·km (convert bus from passenger·km using occupancy)."""
    spec = EF.get(vtype, {})
    unit = spec.get("unit", "km")
    fuel = FUEL_BY_CLASS.get(vtype, next((k for k in spec if k != "unit"), None))
    base = float(spec.get(fuel, 0.0))
    return base if unit == "km" else base * BUS_AVG_OCCUPANCY

EF_PER_VEHICLE = {v: ef_per_vehicle_km(v) for v in veh_cols}

def weekly_scale(day):  return 5 if str(day).strip().lower()=="weekday" else 2
def monthly_scale(day): return 23 if str(day).strip().lower()=="weekday" else 8

def get_presses(day: str, interval: str) -> int:
    d = BUTTON_PRESSES.get(day, {})
    if interval in d: 
        return d[interval]
    k = interval.replace("–","-").replace("—","-").strip()
    return d.get(k, 0)

def scale_profile_to_target(profile: dict, target: int) -> dict:
    """Scale a per-stop mix to EXACT 'target' using proportional rounding."""
    total = sum(profile.values())
    if total == 0:
        return {k: 0 for k in veh_cols}
    raw   = {k: (profile.get(k, 0) / total) * target for k in veh_cols}
    base  = {k: floor(raw[k]) for k in raw}
    rem   = target - sum(base.values())
    order = sorted(veh_cols, key=lambda k: (raw[k] - base[k]), reverse=True)
    for k in order[:rem]:
        base[k] += 1
    return base

def add_buses_to_stop(counts: dict, buses: int, keep_target=True) -> dict:
    """Insert `buses` (both directions total). If keep_target, remove other vehicles first."""
    new_counts = counts.copy()
    if keep_target:
        need = buses
        for cls in REPLACE_ORDER:
            if need <= 0: break
            take = min(new_counts.get(cls, 0), need)
            new_counts[cls] = new_counts.get(cls, 0) - take
            need -= take
    new_counts["Bus"] = new_counts.get("Bus", 0) + buses
    return new_counts

def cap_to_observed(sg_counts: dict, observed_counts: dict) -> dict:
    """Scale down S&G totals (proportionally by class) if they exceed observed throughput."""
    if not CAP_TO_OBSERVED:
        return sg_counts
    sg_total  = sum(sg_counts.values())
    obs_total = sum(observed_counts.values())
    if sg_total <= obs_total or sg_total == 0:
        return sg_counts
    scale = obs_total / sg_total
    raw  = {k: sg_counts[k] * scale for k in veh_cols}
    base = {k: int(raw[k]) for k in raw}
    rem  = obs_total - sum(base.values())
    order = sorted(veh_cols, key=lambda k: (raw[k] - base[k]), reverse=True)
    for k in order[:rem]:
        base[k] += 1
    return base

def per_bus_kg():
    """kg CO2e emitted by 1 bus over the 48 m segment (with R)."""
    return ef_per_vehicle_km("Bus") * L_TOTAL * R_VALUE

# ---------------------------------------------------------------------------------
# PUBLIC API for the app
# ---------------------------------------------------------------------------------
def compute_emissions_stopgo_from_counts(counts_df, day_category: str):
    """
    Use your Stop&Go algorithm with BUTTON_PRESSES / QUEUE_TARGET / STOP_PROFILES to compute emissions.
    Input counts_df schema: interval, direction, vehicle_class, count  (from Tab 1)
    Returns a DataFrame with per-interval/per-class S&G emissions (kgCO2e).
    """
    # Map canonical class names (Tab1) -> notebook vehicle names
    canon_to_nb = {
        "car": "Car", "van": "Van", "truck": "Lorry",
        "motorbike": "Motorbike", "three_wheeler": "Threewheel", "bus": "Bus"
    }

    # Wide table per interval, both directions combined
    df = counts_df.copy()
    df["Vehicle Type"] = df["vehicle_class"].map(canon_to_nb)
    wide = (df.groupby(["interval","Vehicle Type"], as_index=False)["count"].sum()
              .pivot(index="interval", columns="Vehicle Type", values="count")
              .fillna(0)
              .reindex(columns=veh_cols, fill_value=0))
    wide = wide.reset_index().rename(columns={"index":"Time Interval", "interval":"Time Interval"})

    # Main S&G simulation per interval
    rows = []
    for _, r in wide.iterrows():
        interval = r["Time Interval"]
        observed_by_class = {v: int(r.get(v, 0)) for v in veh_cols}
        n_stops = int(get_presses(day_category, interval))
        target  = int(QUEUE_TARGET.get(day_category, 7))
        profiles = STOP_PROFILES.get(day_category, STOP_PROFILES["Weekend"])

        # Build S&G counts across button presses
        summed = {v: 0 for v in veh_cols}
        if n_stops > 0:
            # simple sprinkling of bus events (example: ~1 per 20 presses)
            bus_events = max(0, n_stops // 20)
            bus_every = max(1, n_stops // max(1, bus_events)) if bus_events else 0

            for i in range(n_stops):
                mix = profiles[i % len(profiles)]
                counts_i = scale_profile_to_target(mix, target)
                if bus_events and bus_every and ((i+1) % bus_every == 0):
                    counts_i = add_buses_to_stop(counts_i, buses=BUSES_PER_EVENT_BOTH_DIRS, keep_target=REPLACE_TO_KEEP_TARGET)
                for v in veh_cols:
                    summed[v] += counts_i.get(v, 0)

        # Optionally cap to observed throughput
        sg_by_class_hour = cap_to_observed(summed, observed_by_class)

        # Emissions (hourly / weekly / monthly)
        e_hour = {v: sg_by_class_hour[v] * EF_PER_VEHICLE[v] * L_TOTAL * R_VALUE for v in veh_cols}
        for v in veh_cols:
            rows.append({
                "Time Interval": interval,
                "Day Category": day_category,
                "Vehicle Type": v,
                "S&G Count (combined)": int(sg_by_class_hour[v]),
                "EF (kgCO2e per vehicle·km)": EF_PER_VEHICLE[v],
                "Emission Hourly (kgCO2e)": e_hour[v],
                "Emission Weekly (kgCO2e)": e_hour[v] * weekly_scale(day_category),
                "Emission Monthly (kgCO2e)": e_hour[v] * monthly_scale(day_category),
            })

    out = pd.DataFrame(rows).sort_values(["Time Interval","Vehicle Type"]).reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------------
# OPTIONAL: keep the original notebook script runnable for debugging only.
# It will NOT execute when this module is imported by the app.
# ---------------------------------------------------------------------------------
if __name__ == "__main__":
    # Example: run against a local CSV shaped like your original Kaggle input
    # COUNTS_CSV = "path/to/normal_flow_vehicle_count_weekend.csv"
    # counts = pd.read_csv(COUNTS_CSV)
    # print(compute_emissions_stopgo_from_counts(counts, "Weekend").head())
    pass
