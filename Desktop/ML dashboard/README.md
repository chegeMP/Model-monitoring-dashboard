# ML Monitoring Dashboard

Python dashboard for post-deployment model monitoring across time windows.

## What it tracks

- Data drift: PSI, Wasserstein distance, and mean shift across baseline vs comparison windows
- Confidence behavior: average confidence, class-specific confidence, and calibration drift (Brier score)
- Precision-recall movement: average precision and operating-point movement
- Performance stability: ROC AUC and trend changes over time

## Stack

- Python
- Streamlit
- Pandas / NumPy
- Plotly
- Scikit-learn
- SciPy

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Notes

- The app currently uses synthetic monitoring data with controlled distribution drift.
- You can replace synthetic data by swapping `load_data()` in `app.py` to read production logs or a feature store extract.
