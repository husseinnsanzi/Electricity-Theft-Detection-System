# ⚡ Electricity Theft Detection System

A machine-learning system that flags suspicious electricity-consumption patterns from smart-meter data, framed as a **grid-reliability** problem — built with Rwanda's power network in mind.

**🔗 Live demo:** https://electricity-theft-detection-system-9iw3cmkquwt5juyta8xgvz.streamlit.app

---

## The problem

Electricity theft (non-technical loss) is unmetered consumption: power flows from the grid, but the utility never records or bills it. Beyond lost revenue, this is an engineering problem. Unmetered load is **hidden demand** the system operator cannot see, which distorts demand forecasting, overloads transformers and distribution lines, increases technical losses, and — when hidden demand climbs unnoticed — adds stress that can push a strained grid toward instability or load shedding.

This project detects theft early so a utility (such as Rwanda Energy Group and its subsidiaries) can protect revenue **and** improve grid reliability.

## Dataset

The [SGCC dataset](https://github.com/henryRDlab/ElectricityTheftDetection) released by the State Grid Corporation of China: **42,372 customers**, **1,035 days** of daily kWh readings (Jan 2014 – Oct 2016). It is realistically hard — about **8.5%** of customers are thieves (heavy class imbalance) and roughly **25%** of readings are missing.

## Approach

1. **Cleaning** — missing daily readings are reconstructed per customer by interpolation, with any remaining gaps filled with zero.
2. **Feature engineering** — each customer's 1,034 daily readings are compressed into 15 interpretable behavioural features (mean, variability, zero-day ratio, low-usage ratio, coefficient of variation, skew, biggest single-day drop, etc.), each grounded in real power-system reasoning.
3. **Modelling** — a Random Forest baseline exposed the imbalance trap (91% accuracy while catching only 5% of thieves); class weighting alone was insufficient; the final model is **XGBoost with `scale_pos_weight`** to handle the imbalance.
4. **Honest evaluation** — because the data is imbalanced, the model is judged on **precision, recall, F1 and ROC-AUC**, not accuracy.

## Results (held-out test set)

| Metric | Value |
|---|---|
| ROC-AUC | **0.72** |
| Theft recall | **~0.44** |
| Theft precision | **~0.22** |
| Accuracy | 0.82 |

The model catches roughly **44% of thieves** while flagging a pool where about 1 in 5 is a true thief — over **2× better than random inspection** (8.5% base rate) at directing where inspectors should look.

**Key finding:** the strongest predictors are the **variability** features (`std`, `max`, `iqr`, `cv`, `skew`) — meaning *irregular, erratic consumption* is a clearer fingerprint of theft than simply low usage. The model independently confirmed the pattern visible in the raw consumption curves.

## The app

An interactive [Streamlit dashboard](https://electricity-theft-detection-system-9iw3cmkquwt5juyta8xgvz.streamlit.app): upload smart-meter data (or use the built-in sample), and it ranks every customer by theft probability. A **risk-threshold slider** lets the user trade recall against precision in real time — catch more thieves, or flag only the most suspicious.

## Run it locally

```bash
git clone https://github.com/husseinnsanzi/Electricity-Theft-Detection-System.git
cd Electricity-Theft-Detection-System
pip install -r requirements.txt
streamlit run app.py
```

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · Streamlit · Matplotlib

## Author

**Hussein Nsanzimfura** — BSc Electrical Power Engineering, University of Rwanda.
*Combining power-systems engineering with machine learning for grid reliability in Africa.*

## License

MIT

