import io
from datetime import date
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, silhouette_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Water Supply Interruption Analytics", page_icon="💧", layout="wide")

DATA_PATH = "water_supply_interruption_dataset.csv"
TITLE = "Water Supply Interruption Analytics Dashboard"

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    for col in ["interruption_occurred", "next_day_interruption", "interruption_duration_hours"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    return data

def prepare_features(data):
    x = data.copy().sort_values("date")
    x["day_of_week"] = x["date"].dt.dayofweek
    x["month"] = x["date"].dt.month
    x["day_of_month"] = x["date"].dt.day
    x["previous_day_interruption"] = x["interruption_occurred"].shift(1).fillna(0)
    x["previous_3day_interruptions"] = x["interruption_occurred"].shift(1).rolling(3, min_periods=1).sum().fillna(0)
    x["previous_7day_interruptions"] = x["interruption_occurred"].shift(1).rolling(7, min_periods=1).sum().fillna(0)
    # Only information available on or before the record date is used.
    features = ["day_of_week", "month", "day_of_month", "previous_day_interruption",
                "previous_3day_interruptions", "previous_7day_interruptions",
                "water_availability_status", "pump_equipment_status",
                "maintenance_activity", "affected_area_zone", "reported_cause"]
    return x, features

def build_model(data, algorithm):
    work, features = prepare_features(data)
    work = work.dropna(subset=["next_day_interruption"]).copy()
    work["next_day_interruption"] = work["next_day_interruption"].astype(int)
    split = max(1, int(len(work) * 0.8))
    train, test = work.iloc[:split], work.iloc[split:]
    if test.empty or train["next_day_interruption"].nunique() < 2:
        raise ValueError("Not enough examples from both classes for a chronological train/test evaluation.")
    cat = [c for c in features if work[c].dtype == "object"]
    num = [c for c in features if c not in cat]
    pre = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), num),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat)
    ])
    estimator = DecisionTreeClassifier(max_depth=4, random_state=42, class_weight="balanced") if algorithm == "Decision Tree" else RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42, class_weight="balanced")
    model = Pipeline([("preprocessor", pre), ("classifier", estimator)])
    model.fit(train[features], train["next_day_interruption"])
    pred = model.predict(test[features])
    metrics = {
        "Accuracy": accuracy_score(test["next_day_interruption"], pred),
        "Precision": precision_score(test["next_day_interruption"], pred, zero_division=0),
        "Recall": recall_score(test["next_day_interruption"], pred, zero_division=0),
        "F1-Score": f1_score(test["next_day_interruption"], pred, zero_division=0)
    }
    return model, metrics, test, pred, features

def make_report(data, metrics=None, algo=None):
    out = io.StringIO()
    out.write("WATER SUPPLY INTERRUPTION ANALYTICAL REPORT\n")
    out.write("Barangay San Andres, Bunawan, Agusan del Sur\n\n")
    out.write(f"Records covered: {len(data)}\n")
    out.write(f"Date coverage: {data['date'].min().date()} to {data['date'].max().date()}\n")
    out.write(f"Interruption days: {int(data['interruption_occurred'].sum())}\n")
    out.write(f"Recorded interruption hours: {data['interruption_duration_hours'].sum():.2f}\n\n")
    out.write("Most frequent recorded causes:\n")
    out.write(data.loc[data["interruption_occurred"] == 1, "reported_cause"].value_counts().to_string())
    if metrics:
        out.write(f"\n\nModel: {algo}\n")
        for k, v in metrics.items():
            out.write(f"{k}: {v:.3f}\n")
    out.write("\n\nIMPORTANT: Demonstration dataset only. Replace with approved official records before drawing real operational conclusions.\n")
    return out.getvalue()

st.title("💧 " + TITLE)
st.caption("Analysis and Prediction of Water Supply Interruption Patterns in Barangay Water Systems in Barangay San Andres, Bunawan, Agusan del Sur")
st.warning("DEMONSTRATION DATA: The bundled CSV contains synthetic sample records for testing the dashboard. It is not an official record of Barangay San Andres. Replace it with authorized, verified barangay records before using findings for actual decisions.")

try:
    raw = load_data()
except Exception as e:
    st.error(f"Dataset could not be loaded: {e}")
    st.stop()

with st.sidebar:
    st.header("Dashboard Navigation")
    page = st.radio("Select module", [
        "1. Data Exploration", "2. Data Mining Analysis", "3. Interactive Visualization",
        "4. Interpretation and Insights", "5. Decision Support", "6. Reporting"
    ])
    st.divider()
    st.subheader("Filters")
    min_date, max_date = raw["date"].min().date(), raw["date"].max().date()
    selected_dates = st.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
        start_date, end_date = selected_dates
    else:
        start_date, end_date = min_date, max_date
    cause_options = sorted(raw["reported_cause"].dropna().unique().tolist())
    selected_causes = st.multiselect("Reported cause", cause_options, default=cause_options)
    status_options = sorted(raw["water_availability_status"].dropna().unique().tolist())
    selected_status = st.multiselect("Water availability status", status_options, default=status_options)
    zone_options = sorted(raw["affected_area_zone"].dropna().unique().tolist())
    selected_zones = st.multiselect("Affected area / zone", zone_options, default=zone_options)

data = raw[
    raw["date"].dt.date.between(start_date, end_date) &
    raw["reported_cause"].isin(selected_causes) &
    raw["water_availability_status"].isin(selected_status) &
    raw["affected_area_zone"].isin(selected_zones)
].copy()
if data.empty:
    st.info("No records match the selected filters. Adjust the filters in the sidebar.")
    st.stop()

total = len(data)
interruptions = int(data["interruption_occurred"].sum())
hours = float(data["interruption_duration_hours"].sum())
rate = interruptions / total * 100 if total else 0

if page == "1. Data Exploration":
    st.header("1. Data Exploration")
    a,b,c,d = st.columns(4)
    a.metric("Recorded days", f"{total:,}")
    b.metric("Interruption days", f"{interruptions:,}")
    c.metric("Recorded interruption hours", f"{hours:,.2f}")
    d.metric("Interruption rate", f"{rate:.1f}%")
    st.subheader("Dataset overview")
    st.write(f"**Rows:** {len(data)} | **Columns:** {len(data.columns)} | **Date coverage:** {data.date.min().date()} to {data.date.max().date()}")
    st.dataframe(data.head(20), use_container_width=True)
    st.subheader("Summary statistics")
    st.dataframe(data[["interruption_occurred","interruption_duration_hours"]].describe().T, use_container_width=True)
    l,r = st.columns(2)
    with l:
        st.plotly_chart(px.histogram(data, x="interruption_duration_hours", nbins=20, title="Distribution of interruption duration (hours)"), use_container_width=True)
    with r:
        st.plotly_chart(px.histogram(data, x="reported_cause", color="reported_cause", title="Distribution of recorded causes"), use_container_width=True)
    st.subheader("Missing-value analysis")
    missing = data.isna().sum().rename("Missing values").to_frame()
    missing["Missing (%)"] = (missing["Missing values"] / len(data) * 100).round(2)
    st.dataframe(missing, use_container_width=True)

elif page == "2. Data Mining Analysis":
    st.header("2. Data Mining Analysis")
    st.markdown("The classification target is whether an interruption occurs on the **following day**. A chronological 80/20 split is used so later dates are evaluated as unseen data.")
    algo = st.selectbox("Classification algorithm", ["Decision Tree", "Random Forest"])
    try:
        model, metrics, test, pred, features = build_model(raw, algo)
        st.subheader(f"{algo} evaluation")
        cols = st.columns(4)
        for col, (name, value) in zip(cols, metrics.items()):
            col.metric(name, f"{value:.3f}")
        cm = confusion_matrix(test["next_day_interruption"].astype(int), pred, labels=[0,1])
        fig = px.imshow(cm, text_auto=True, x=["Predicted No", "Predicted Yes"], y=["Actual No", "Actual Yes"],
                        labels=dict(x="Prediction", y="Actual"), title="Confusion matrix")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Metrics are computed on the chronological test portion of the bundled demonstration dataset.")
        latest = raw.sort_values("date").iloc[-1]
        st.subheader("Next-day interruption estimate")
        latest_work, _ = prepare_features(raw)
        row = latest_work.iloc[[-1]][features]
        probability = model.predict_proba(row)[0]
        classes = list(model.named_steps["classifier"].classes_)
        yes_prob = float(probability[classes.index(1)]) if 1 in classes else 0.0
        st.metric("Estimated probability of interruption tomorrow", f"{yes_prob*100:.1f}%")
        st.caption("This is a model estimate based on the latest row in the dataset, not a confirmed service advisory.")
    except Exception as e:
        st.error(f"Classification could not be evaluated: {e}")
    st.divider()
    st.subheader("Complementary technique: K-Means clustering")
    cluster_cols = ["interruption_duration_hours", "interruption_occurred"]
    cluster_data = data[cluster_cols].dropna()
    if len(cluster_data) >= 4 and cluster_data.nunique().min() > 1:
        k = st.slider("Number of clusters (K)", 2, min(6, len(cluster_data)-1), 3)
        scaled = StandardScaler().fit_transform(cluster_data)
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(scaled)
        score = silhouette_score(scaled, labels) if len(set(labels)) > 1 else np.nan
        clustered = data.loc[cluster_data.index].copy()
        clustered["cluster"] = labels.astype(str)
        st.metric("Silhouette score", f"{score:.3f}")
        st.plotly_chart(px.scatter(clustered, x="interruption_duration_hours", y="interruption_occurred", color="cluster",
                                   hover_data=["date","reported_cause"], title="K-Means cluster profiles"), use_container_width=True)
        st.dataframe(clustered.groupby("cluster").agg(days=("date","count"), interruption_days=("interruption_occurred","sum"),
                                                       average_duration=("interruption_duration_hours","mean")).round(2), use_container_width=True)
    else:
        st.info("Not enough varied numerical records for meaningful K-Means clustering in this filtered subset.")

elif page == "3. Interactive Visualization":
    st.header("3. Interactive Visualization")
    st.markdown("Explore interruption trends, compare causes and zones, and inspect individual records.")
    trend = data.set_index("date").resample("W")["interruption_occurred"].sum().reset_index()
    st.plotly_chart(px.line(trend, x="date", y="interruption_occurred", markers=True, title="Weekly interruption frequency"), use_container_width=True)
    l,r = st.columns(2)
    with l:
        cause_counts = data[data.interruption_occurred == 1]["reported_cause"].value_counts().reset_index()
        cause_counts.columns = ["cause","count"]
        st.plotly_chart(px.bar(cause_counts, x="cause", y="count", title="Interruptions by reported cause"), use_container_width=True)
    with r:
        zone_counts = data.groupby("affected_area_zone")["interruption_occurred"].sum().reset_index()
        st.plotly_chart(px.bar(zone_counts, x="affected_area_zone", y="interruption_occurred", title="Interruption comparison by zone"), use_container_width=True)
    st.subheader("Drill-down records")
    drill = data[data.interruption_occurred == 1].sort_values("date", ascending=False)
    st.dataframe(drill, use_container_width=True)

elif page == "4. Interpretation and Insights":
    st.header("4. Interpretation and Insights")
    cause_counts = data[data.interruption_occurred == 1]["reported_cause"].value_counts()
    if interruptions:
        top_cause = cause_counts.index[0] if len(cause_counts) else "Not available"
        top_count = int(cause_counts.iloc[0]) if len(cause_counts) else 0
        longest = data.loc[data.interruption_duration_hours.idxmax()]
        st.markdown(f"- **Interruption frequency:** {interruptions} of {total} filtered records show an interruption ({rate:.1f}%).")
        st.markdown(f"- **Most recorded cause:** {top_cause} ({top_count} records).")
        st.markdown(f"- **Longest recorded interruption:** {longest.interruption_duration_hours:.2f} hours on {longest.date.date()}.")
        weekly = data.set_index("date").resample("W")["interruption_occurred"].sum()
        if len(weekly):
            st.markdown(f"- **Highest-interruption week in the selected period:** week ending {weekly.idxmax().date()} with {int(weekly.max())} interruption day(s).")
    else:
        st.info("No interruptions appear in the selected records. This describes the selected data only.")
    st.caption("These are descriptive findings from the selected dataset. With the bundled synthetic data, they are demonstrations and must not be presented as actual Barangay San Andres findings.")
    st.subheader("How to read the prediction")
    st.write("The classification model estimates whether an interruption may occur on the next day using historical and operational fields. Review model metrics, especially Recall and the Confusion Matrix, before relying on predictions.")

elif page == "5. Decision Support":
    st.header("5. Decision Support")
    st.markdown("The following are decision-support prompts linked to recorded indicators. Confirm each issue with the water-system operator before taking action.")
    cause_counts = data[data.interruption_occurred == 1]["reported_cause"].value_counts()
    top_cause = cause_counts.index[0] if len(cause_counts) else None
    long_events = data[data.interruption_duration_hours >= 4]
    c1,c2,c3 = st.columns(3)
    c1.metric("Priority interruption days", len(long_events))
    c2.metric("Most frequent cause", top_cause or "No recorded cause")
    c3.metric("Average duration (hours)", f"{data.loc[data.interruption_occurred==1,'interruption_duration_hours'].mean():.2f}" if interruptions else "0.00")
    actions = []
    if top_cause == "Power Interruption":
        actions.append("Coordinate with the electricity provider and review backup-power readiness.")
    elif top_cause == "Pump Failure":
        actions.append("Prioritize pump inspection, preventive maintenance, and availability of essential spare parts.")
    elif top_cause == "Low Water Level":
        actions.append("Monitor source and storage levels and review demand and supply schedules.")
    elif top_cause == "Leakage":
        actions.append("Inspect distribution lines and prioritize verified leak reports for repair.")
    elif top_cause == "Maintenance":
        actions.append("Review maintenance schedules and communicate planned service interruptions in advance.")
    else:
        actions.append("Improve cause documentation so recurring operational issues can be identified.")
    if len(long_events):
        actions.append("Review interruption events lasting four hours or longer and assess whether follow-up inspection is needed.")
    if rate >= 20:
        actions.append("Review the selected period for repeated interruption days and consider a focused maintenance assessment.")
    else:
        actions.append("Continue routine monitoring and update daily logs consistently.")
    st.subheader("Recommended management actions")
    for i, action in enumerate(actions, 1):
        st.write(f"{i}. {action}")
    st.subheader("Priority indicators")
    priority = data[data.interruption_occurred == 1].groupby("reported_cause").agg(
        occurrences=("date","count"), total_hours=("interruption_duration_hours","sum"),
        average_hours=("interruption_duration_hours","mean")).sort_values(["occurrences","total_hours"], ascending=False)
    st.dataframe(priority.round(2), use_container_width=True)
    st.caption("Recommendations are rule-based prompts from the selected records, not automatic instructions or verified engineering diagnoses.")

elif page == "6. Reporting":
    st.header("6. Reporting")
    st.markdown("Download a filtered data extract and a concise analytical summary for review by authorized decision-makers.")
    st.download_button("Download filtered records (CSV)", data=data.to_csv(index=False).encode("utf-8"),
                       file_name="water_interruption_filtered_records.csv", mime="text/csv")
    report = make_report(data)
    st.download_button("Download analytical summary (TXT)", data=report.encode("utf-8"),
                       file_name="water_interruption_analytical_report.txt", mime="text/plain")
    st.subheader("Report preview")
    st.code(report, language="text")
    st.info("For the final capstone submission, use only records approved by Barangay San Andres personnel and document the data collection period and permission.")

st.divider()
st.caption("Capstone Project | Barangay San Andres, Bunawan, Agusan del Sur | Streamlit + Plotly + Scikit-learn")
