import streamlit as st
import pandas as pd
from pathlib import Path

from core.io_utils import (
    ensure_dirs,
    save_upload,
    timestamped_name,
    validate_counts_schema,
    sanitize_filename,   # ✅ for Windows-safe filenames
)
from core.config import INTERVALS, DIRECTIONS
from core.emissions import emissions_normal_flow, emissions_stop_go, load_factors
from core.counting import run_counting_pipeline

APP_ROOT = Path(__file__).parent
DATA_DIR = APP_ROOT / "data"
UPLOADS = DATA_DIR / "uploads"
OUTPUTS = DATA_DIR / "outputs"
FACTORS_FILE = APP_ROOT / "factors" / "emission_factors.csv"
MODELS_DIR = APP_ROOT / "models"

ensure_dirs([UPLOADS, OUTPUTS, MODELS_DIR])

st.set_page_config(page_title="Traffic Emissions (MVP)", layout="wide")
st.title("Vision-based GHG Estimator")
st.caption("Upload video or counts → compute emissions for Normal Flow and Stop-and-Go")

with st.sidebar:
    st.header("Settings")
    chosen_interval = st.selectbox("Time interval", options=list(INTERVALS.keys()), index=0)
    chosen_direction = st.selectbox("Flow direction", options=DIRECTIONS, index=0)
    st.markdown("---")
    model_path = st.text_input("YOLOv11 weights path", value=str(MODELS_DIR / "yolov11_custom.pt"))
    st.markdown("---")
    factors_df = load_factors(FACTORS_FILE)
    st.success(f"Loaded emission factors: {len(factors_df)} rows")
    st.markdown("---")
    st.caption("Outputs are written to ./data/outputs")

T1, T2, T3, T4 = st.tabs([
    "🎥 Video → Vehicle Counts",
    "📈 Counts → Emissions (Normal)",
    "🚦 Counts → Emissions (Stop-and-Go)",
    "📂 Results"
])

# -------------------------------------------------
# TAB 1: Video → Vehicle Counts
# -------------------------------------------------
with T1:
    st.subheader("Upload a traffic video → run YOLOv11 counting")
    video_file = st.file_uploader("Upload MP4 / MOV", type=["mp4","mov","avi","mkv"], accept_multiple_files=False)
    colA, colB = st.columns([1,1])
    with colA:
        min_conf = st.slider("Detection confidence", 0.1, 0.9, 0.4, 0.05)
    with colB:
        iou = st.slider("NMS IoU", 0.1, 0.9, 0.5, 0.05)

    if st.button("Run counting", disabled=video_file is None, use_container_width=True):
        if video_file is None:
            st.warning("Please upload a video first.")
        else:
            saved_path = save_upload(video_file, UPLOADS)
            with st.status("Running counting pipeline…"):
                counts_df = run_counting_pipeline(
                    video_path=saved_path,
                    model_path=Path(model_path),
                    direction=chosen_direction,
                    interval_key=chosen_interval,
                    conf=min_conf,
                    iou=iou,
                )
                validate_counts_schema(counts_df)

                # ✅ sanitize names before saving (Windows-safe, no double .csv)
                safe_interval  = sanitize_filename(chosen_interval)
                safe_direction = sanitize_filename(chosen_direction)
                out_name = timestamped_name(prefix="counts_", suffix=f"{safe_interval}_{safe_direction}")
                out_path = OUTPUTS / out_name
                counts_df.to_csv(out_path, index=False)

            st.success("Counting completed.")
            st.dataframe(counts_df.head(50))
            st.download_button("⬇️ Download counts CSV", data=counts_df.to_csv(index=False),
                               file_name=out_name, mime="text/csv")

# -------------------------------------------------
# TAB 2: Counts → Emissions (Normal Flow)
# -------------------------------------------------
with T2:
    st.subheader("Upload vehicle-count CSV → Emissions (Normal Flow)")
    cnt_csv = st.file_uploader("Upload counts CSV", type=["csv"], key="cnt_norm")
    distance_km = st.number_input(
        "Assumed average distance travelled within segment (km)",
        min_value=0.05, max_value=10.0, value=0.5, step=0.05
    )

    if st.button("Compute emissions (Normal)", disabled=cnt_csv is None, use_container_width=True):
        df = pd.read_csv(cnt_csv)
        validate_counts_schema(df)
        factors_df = load_factors(FACTORS_FILE)
        result = emissions_normal_flow(df, factors_df, distance_km)

        safe_interval  = sanitize_filename(chosen_interval)
        safe_direction = sanitize_filename(chosen_direction)
        out_name = timestamped_name(prefix="emissions_normal_", suffix=f"{safe_interval}_{safe_direction}")
        out_path = OUTPUTS / out_name
        result.to_csv(out_path, index=False)

        st.success("Emissions computed (Normal Flow).")
        st.dataframe(result)
        st.download_button("⬇️ Download emissions CSV (Normal)", data=result.to_csv(index=False),
                           file_name=out_name, mime="text/csv")

# -------------------------------------------------
# TAB 3: Counts → Emissions (Stop-and-Go)
# -------------------------------------------------
# --- in the imports you already have ---
from core.io_utils import (
    ensure_dirs, save_upload, timestamped_name, validate_counts_schema, sanitize_filename
)
from core.config import INTERVALS, DIRECTIONS
from core.emissions import emissions_normal_flow, emissions_stop_go, load_factors

# --- in the sidebar (ADD this line under chosen_direction) ---
day_category = st.selectbox("Day category", options=["Weekend","Weekday"], index=0)

# --- TAB 3 (replace your whole T3 block) ---
with T3:
    st.subheader("Upload stop-and-go counts CSV (with your Tab-1 counts) → Emissions (Stop-and-Go)")
    st.caption("Upload the CSV from Tab 1 (per-direction counts). The app will use your S&G algorithm to estimate queue emissions.")
    cnt_sg_csv = st.file_uploader("Upload counts CSV", type=["csv"], key="cnt_sg")
    cycle_time_s = st.number_input("Traffic light cycle time (s)", min_value=20, max_value=300, value=120, step=5)

    if st.button("Compute emissions (Stop-and-Go)", disabled=cnt_sg_csv is None, use_container_width=True):
        df = pd.read_csv(cnt_sg_csv)
        # ✅ only the base schema is required for S&G now
        validate_counts_schema(df, require_stopgo=False)

        # 🔁 call your notebook-based S&G algorithm (now wired through core.emissions)
        result = emissions_stop_go(df, day_category)

        safe_interval  = sanitize_filename(chosen_interval)
        safe_direction = sanitize_filename(chosen_direction)
        out_name = timestamped_name(prefix="emissions_stopgo_", suffix=f"{safe_interval}_{safe_direction}")
        out_path = OUTPUTS / out_name
        result.to_csv(out_path, index=False)

        st.success("Emissions computed (Stop-and-Go).")
        st.dataframe(result)
        st.download_button("⬇️ Download emissions CSV (Stop-and-Go)", data=result.to_csv(index=False),
                           file_name=out_name, mime="text/csv")


# -------------------------------------------------
# TAB 4: Results viewer
# -------------------------------------------------
with T4:
    st.subheader("Recent outputs")
    outs = sorted((OUTPUTS).glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not outs:
        st.info("No outputs yet.")
    else:
        for p in outs[:20]:
            st.write(f"• {p.name}")
            with st.expander("Preview"):
                try:
                    st.dataframe(pd.read_csv(p).head(200))
                except Exception as e:
                    st.error(f"Failed to preview: {e}")
