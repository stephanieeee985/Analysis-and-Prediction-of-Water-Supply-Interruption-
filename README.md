# Water Supply Interruption Analytics Dashboard

Capstone title: **Analysis and Prediction of Water Supply Interruption Patterns in Barangay Water Systems in Barangay San Andres, Bunawan, Agusan del Sur**

## Included files
- `app.py` — Streamlit dashboard with all six required modules.
- `water_supply_interruption_dataset.csv` — bundled synthetic demonstration dataset.
- `requirements.txt` — Python dependencies.

## Important data notice
The included CSV is **synthetic demonstration data**, not an official record of Barangay San Andres. It is included so the dashboard opens immediately without asking the user to upload a CSV in the app. For the actual research, replace this file with historical records obtained with permission from the authorized barangay water-system personnel/operator. Keep the same column names or adjust the code accordingly.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy with GitHub and Streamlit Community Cloud
1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt`, and `water_supply_interruption_dataset.csv` to the repository root.
3. In Streamlit Community Cloud, select the repository, branch, and `app.py`.
4. Deploy.

## Modules
1. Data Exploration
2. Data Mining Analysis (Decision Tree, Random Forest, K-Means)
3. Interactive Visualization (filters, comparisons, drill-down)
4. Interpretation and Insights
5. Decision Support
6. Reporting (CSV and TXT downloads)

## Methodology notes
- Classification target: next-day interruption status.
- Chronological 80/20 train/test split.
- Accuracy, Precision, Recall, F1-score, and Confusion Matrix.
- K-Means clustering with Silhouette Score where the selected data support it.
- Prediction features use information available on or before the record date; the next-day target is not used as an input.
