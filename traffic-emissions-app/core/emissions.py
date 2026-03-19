from pathlib import Path
import pandas as pd

def load_factors(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"vehicle_class", "factor_g_per_km_normal", "factor_g_per_s_idle", "factor_g_per_event_accel"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Emission factors file missing columns: {missing}")
    return df

def emissions_normal_flow(counts_df: pd.DataFrame, factors_df: pd.DataFrame, distance_km: float) -> pd.DataFrame:
    merged = counts_df.merge(factors_df[["vehicle_class", "factor_g_per_km_normal"]], on="vehicle_class", how="left")
    merged["emission_g"] = merged["count"] * distance_km * merged["factor_g_per_km_normal"]
    out = (
        merged[["interval", "direction", "vehicle_class", "count", "emission_g"]]
        .groupby(["interval", "direction", "vehicle_class"], as_index=False)
        .sum()
    )
    out["emission_kg"] = out["emission_g"] / 1000.0
    out["emission_tonnes"] = out["emission_kg"] / 1000.0
    return out

def emissions_stop_go(counts_df: pd.DataFrame, day_category: str) -> pd.DataFrame:
    """
    Wraps the notebook-based Stop&Go algorithm so the app can use it directly with Tab-1 counts CSV.
    """
    from notebooks_converted.emission_stopgo import compute_emissions_stopgo_from_counts
    return compute_emissions_stopgo_from_counts(counts_df, day_category)

