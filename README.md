# Telco Customer Segmentation

Data Mining assignment: customer segmentation of the
[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
dataset, presented as a Streamlit dashboard.

**Live app:** https://telcosegmentation-e6esddxmpdmn7va3qufpmh.streamlit.app/

## Method
- Cleaning: 11 blank `TotalCharges` (all `tenure = 0`) set to 0
- Excluded from clustering: `customerID`, `Churn`
- 3 numeric variables (z-score) and 16 categorical variables
- K-Prototypes, gamma = 0.5, Huang initialisation, 10 runs, random state 42
- k chosen with the elbow method and silhouette (k = 2 to 8)
- Compared with K-Means, K-Modes and K-Medoids (Gower)

## Results (k = 3)
| Segment | Customers | Share | Avg tenure (months) | Avg monthly ($) | Churn |
|---|---|---|---|---|---|
| New, at-risk internet users | 3,270 | 46.4% | 15.5 | 69.1 | 43.8% |
| Loyal premium bundlers | 2,175 | 30.9% | 58.6 | 89.7 | 14.7% |
| Basic phone-focused savers | 1,598 | 22.7% | 31.2 | 21.8 | 7.3% |

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit dashboard |
| `data_utils.py` | Data loading and cleaning |
| `clustering.py` | Analysis; writes the files in `results/` |
| `data/` | Dataset |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
To redo the clustering (a few minutes):
```bash
pip install -r requirements-analysis.txt
python clustering.py
```
