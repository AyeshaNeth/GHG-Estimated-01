from pathlib import Path
import pandas as pd
import streamlit as st
from datetime import datetime
import re

def ensure_dirs(paths):
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)

def sanitize_filename(s: str) -> str:
    # normalize fancy punctuation first
    s = s.replace("–", "-").replace("—", "-").replace("→", " to ")
    # replace Windows-reserved characters and colons
    s = re.sub(r'[<>:"/\\|?*]', "-", s)
    s = s.replace(":", "-")
    # collapse whitespace to underscores
    s = re.sub(r"\s+", "_", s).strip("_")
    # avoid trailing dots/spaces which Windows hates
    return s.strip(" .")

def save_upload(uploaded_file, uploads_dir: Path) -> Path:
    uploads_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(uploaded_file.name)
    dest = uploads_dir / safe_name
    with open(dest, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return dest

def timestamped_name(prefix: str, suffix: str, ext: str = "csv") -> str:
    # suffix should NOT include ".csv" — we add it here
    t = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"{prefix}{t}_{suffix}"
    return sanitize_filename(base) + f".{ext}"

# --------- schemas ---------
REQUIRED_COUNT_COLS = ["interval", "direction", "vehicle_class", "count"]
STOPGO_EXTRA_COLS   = ["idle_time_s", "accel_events"]

def validate_counts_schema(df: pd.DataFrame, require_stopgo: bool = False):
    missing = [c for c in REQUIRED_COUNT_COLS if c not in df.columns]
    if missing:
        st.stop()
        raise ValueError(f"Counts CSV missing required columns: {missing}")
    if require_stopgo:
        missing2 = [c for c in STOPGO_EXTRA_COLS if c not in df.columns]
        if missing2:
            st.stop()
            raise ValueError(f"Stop&Go CSV missing extra columns: {missing2}")
    if (df["count"] < 0).any():
        st.warning("Some counts are negative — please verify input.")
