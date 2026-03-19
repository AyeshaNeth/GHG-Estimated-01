# Traffic Emissions Web App — MVP

## 1) Create env & install
```
python -m venv .venv
# Windows PowerShell:
. .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2) Put your model
Your uploaded weight file was copied to: `models/yolov11_custom.pt`

## 3) Start the app
```
streamlit run app.py
```

## 4) Integrations from your notebooks
We converted your notebooks to .py here:
- notebooks_converted/vehicle_tracking_normal.py   → ok
- notebooks_converted/emission_normal.py           → ok
- notebooks_converted/emission_stopgo.py           → ok

### Next steps
- Open `core/counting.py` and replace the placeholder with calls into your converted code (or paste your functions directly).
- Open `core/emissions.py` and replace the placeholder math with your calibrated formulas.

## 5) Notes
- Ensure your output DataFrame for counting contains columns: `interval, direction, vehicle_class, count`.
- For Stop&Go emissions, include extra columns: `idle_time_s, accel_events` (or adapt code and schema checks accordingly).
