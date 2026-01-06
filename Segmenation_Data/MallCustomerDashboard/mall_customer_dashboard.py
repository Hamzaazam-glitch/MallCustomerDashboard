# mall_customer_dashboard.py
import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
import io
import os

# Page config
st.set_page_config(
    page_title="Mall Customers — Segmentation Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------
# Helper functions
# -------------------------
def preprocess(df, use_gender=False, use_age=True):
    """
    Returns:
      original_df (copy),
      df_features (original-scale features used for clustering),
      df_scaled (scaled features used for clustering),
      scaler (fitted StandardScaler),
      used_features (list of feature names)
    """
    df = df.copy()
    # Encode gender to numeric column but keep original 'Gender'
    if "Gender" in df.columns:
        df["Gender_encoded"] = df["Gender"].map(lambda x: 1 if str(x).lower().startswith("f") else 0)
    else:
        df["Gender_encoded"] = 0

    features = []
    if use_age and "Age" in df.columns:
        features.append("Age")
    if "Annual Income (k$)" in df.columns:
        features.append("Annual Income (k$)")
    if "Spending Score (1-100)" in df.columns:
        features.append("Spending Score (1-100)")
    if use_gender:
        features.append("Gender_encoded")

    # Drop rows with missing values in chosen features (only for clustering subset)
    df_features = df[features].dropna().reset_index(drop=True)

    # Fit scaler on df_features and return scaled dataframe (columns preserved)
    scaler = StandardScaler()
    if len(df_features) > 0:
        df_scaled = pd.DataFrame(scaler.fit_transform(df_features), columns=features)
    else:
        df_scaled = pd.DataFrame(columns=features)

    return df, df_features, df_scaled, scaler, features

def plot_histogram(df, col):
    fig, ax = plt.subplots(figsize=(6,4))
    sns.histplot(df[col], bins=20, kde=True, ax=ax)
    ax.set_title(f"Distribution of {col}")
    ax.set_ylabel("Count")
    plt.tight_layout()
    return fig

def plot_boxplot(df, col):
    fig, ax = plt.subplots(figsize=(4,4))
    sns.boxplot(y=df[col], ax=ax)
    ax.set_title(f"Boxplot of {col}")
    plt.tight_layout()
    return fig

def plot_scatter(df, x, y, hue=None, title=None):
    fig, ax = plt.subplots(figsize=(6,5))
    sns.scatterplot(data=df, x=x, y=y, hue=hue, palette="Set1", ax=ax, s=60, edgecolor='w', alpha=0.9)
    ax.set_title(title or f"{y} vs {x}")
    plt.tight_layout()
    return fig

def plot_heatmap(df, features):
    fig, ax = plt.subplots(figsize=(6,5))
    corr = df[features].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    return fig

def elbow_plot(scaled_df, features):
    wcss = []
    Ks = range(1,11)
    for k in Ks:
        kmeans = KMeans(n_clusters=k, init="k-means++", random_state=42)
        kmeans.fit(scaled_df[features])
        wcss.append(kmeans.inertia_)
    fig, ax = plt.subplots(figsize=(6,4))
    ax.plot(Ks, wcss, marker='o')
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("WCSS")
    ax.set_title("Elbow Method")
    plt.tight_layout()
    return fig, Ks, wcss

def silhouette_scores(scaled_df, features):
    scores = {}
    # only compute when there are enough samples
    n_samples = scaled_df.shape[0]
    for k in range(2, min(11, n_samples)):
        kmeans = KMeans(n_clusters=k, init="k-means++", random_state=42)
        labels = kmeans.fit_predict(scaled_df[features])
        # silhouette requires at least 2 clusters and less than n_samples clusters
        if len(set(labels)) > 1 and n_samples > k:
            scores[k] = round(silhouette_score(scaled_df[features], labels), 3)
        else:
            scores[k] = None
    return scores

def plot_cluster_scatter(original_df, scaled_df, features, kmeans, scaler, used_features):
    """
    Plot clusters in original units. Convert centroids from scaled space to original units
    using scaler.inverse_transform (scaler was fitted on df_features).
    """
    # Determine x and y for plot (prefer Annual Income & Spending Score if present)
    x_col = "Annual Income (k$)" if "Annual Income (k$)" in used_features else (used_features[0] if used_features else None)
    y_col = "Spending Score (1-100)" if "Spending Score (1-100)" in used_features else (used_features[1] if len(used_features) > 1 else (used_features[0] if used_features else None))

    if x_col is None or y_col is None:
        # fallback to first two features if available
        if len(used_features) >= 2:
            x_col, y_col = used_features[0], used_features[1]
        else:
            # nothing to plot
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "Not enough numeric features to plot clusters", ha='center')
            return fig

    # Build plot
    fig, ax = plt.subplots(figsize=(7,5))
    sns.scatterplot(x=original_df[x_col], y=original_df[y_col], hue=original_df["Cluster"], palette="tab10", s=70, edgecolor='k', ax=ax)

    # compute centroids in original units
    try:
        centers_scaled = kmeans.cluster_centers_
        centers_original = scaler.inverse_transform(centers_scaled)
        xi = used_features.index(x_col)
        yi = used_features.index(y_col)
        ax.scatter(centers_original[:, xi], centers_original[:, yi], c='black', s=220, marker='X', label='Centroids')
    except Exception:
        try:
            ax.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], c='black', s=220, marker='X', label='Centroids')
        except Exception:
            pass

    ax.set_title(f"Customer Segments (K = {kmeans.n_clusters})")
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.legend()
    plt.tight_layout()
    return fig

# -------------------------
# UI - Sidebar controls
# -------------------------
st.sidebar.header("Controls & Options")
st.sidebar.markdown("Upload dataset & choose options for analysis")

uploaded = st.sidebar.file_uploader("Upload Mall Customer CSV", type=["csv"])
# If user does not upload, try to auto-load a local file named 'Mall_Customers.csv' if exists
auto_local_load = False
local_filename = "Mall_Customers.csv"
if (not uploaded) and os.path.exists(local_filename):
    try:
        _ = open(local_filename)
        auto_local_load = True
    except Exception:
        auto_local_load = False

use_demo = st.sidebar.checkbox("Use demo sample dataset (if no file uploaded)", value=not auto_local_load)

include_age = st.sidebar.checkbox("Include Age in clustering", value=True)
include_gender = st.sidebar.checkbox("Include Gender in clustering", value=False)
n_clusters = st.sidebar.slider("K-Means: Number of clusters (k)", 2, 10, 5)
show_pairplot = st.sidebar.checkbox("Show Pairplot (may take longer)", value=False)
clustering_algo = st.sidebar.selectbox("Clustering algorithm to highlight", ["KMeans", "DBSCAN"])

# -------------------------
# Load data (uploaded or demo or local file)
# -------------------------
if uploaded:
    try:
        data = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Could not read uploaded file: {e}")
        st.stop()
else:
    if auto_local_load:
        try:
            data = pd.read_csv(local_filename)
            st.sidebar.info(f"Loaded local file: {local_filename}")
        except Exception as e:
            st.error(f"Could not read local file {local_filename}: {e}")
            st.stop()
    elif use_demo:
        # Demo subset based on the dataset you provided (smaller subset for quick demo)
        demo_csv = """CustomerID,Gender,Age,Annual Income (k$),Spending Score (1-100)
1,Male,19,15,39
2,Male,21,15,81
3,Female,20,16,6
4,Female,23,16,77
5,Female,31,17,40
6,Female,22,17,76
7,Female,35,18,6
8,Female,23,18,94
9,Male,64,19,3
10,Female,30,19,72
11,Male,67,19,14
12,Female,35,19,99
13,Male,58,20,15
14,Male,24,20,77
15,Female,37,20,13
16,Female,22,20,79
17,Female,35,21,35
18,Female,20,21,66
19,Male,52,23,29
20,Male,35,23,98
21,Female,35,24,35
22,Male,25,24,73
23,Female,46,25,5
24,Male,31,25,73
25,Female,54,28,14
26,Male,29,28,82
27,Female,45,28,32
28,Male,30,28,61
29,Female,23,29,31
30,Male,49,29,87
""".strip()
        data = pd.read_csv(io.StringIO(demo_csv))
        st.sidebar.info("Using a small demo subset that mirrors Mall Customers dataset structure.")
    else:
        st.warning("Please upload a CSV file or place 'Mall_Customers.csv' in the app folder or enable demo dataset.")
        st.stop()

# Basic dataset checks and header
st.title("🛍️ Mall Customer Segmentation — Professional Dashboard")
st.markdown("**Dataset preview & quick facts** — below you'll find quick checks and a preview of the loaded dataset.")

col_a, col_b = st.columns([2,1])
with col_a:
    st.dataframe(data.head(10))
with col_b:
    st.metric("Rows", data.shape[0])
    st.metric("Columns", data.shape[1])

# Basic data info & storytelling
st.markdown("### 🔎 Data Quality & Summary")
missing = data.isna().sum().sum()
dupes = data.duplicated().sum()
st.write(f"- Missing values (total): **{missing}**")
st.write(f"- Duplicate rows: **{dupes}**")
st.write("**Descriptive statistics**")
st.dataframe(data.describe().T)

st.info("""
**Story (Data Understanding):**  
This dataset contains basic demographic & transactional proxies: _Age, Gender, Annual Income_ and a _Spending Score_.  
We use these fields to discover groups of customers who behave similarly. This helps marketing & operations to target the right customers with the right offers.
""")

# -------------------------
# Top-row visualizations
# -------------------------
st.markdown("---")
st.subheader("Overview Visuals — Quick insights")
c1, c2, c3 = st.columns(3)

with c1:
    if "Gender" in data.columns:
        gender_counts = data["Gender"].value_counts()
        fig1, ax1 = plt.subplots(figsize=(4,3))
        ax1.pie(gender_counts.values, labels=gender_counts.index, autopct="%1.1f%%", startangle=140)
        ax1.set_title("Gender Distribution")
        st.pyplot(fig1)
        st.caption("Story: Pie chart shows the gender balance — useful to see if marketing should target a specific segment.")

with c2:
    if "Age" in data.columns:
        fig2 = plot_histogram(data, "Age")
        st.pyplot(fig2)
        st.caption("Story: Age distribution helps understand the primary age groups visiting the mall.")

with c3:
    if "Annual Income (k$)" in data.columns:
        fig3 = plot_histogram(data, "Annual Income (k$)")
        st.pyplot(fig3)
        st.caption("Story: Income distribution shows purchasing power variation across customers.")

st.markdown("---")

# -------------------------
# EDA Detailed section
# -------------------------
st.subheader("Exploratory Data Analysis (EDA) — What the data is telling us")
eda_col1, eda_col2 = st.columns(2)

with eda_col1:
    st.write("### Spending Score Boxplot")
    if "Spending Score (1-100)" in data.columns:
        fig_box = plot_boxplot(data, "Spending Score (1-100)")
        st.pyplot(fig_box)
        st.caption("Story: Boxplot highlights spread & possible outliers in spending behavior.")

    st.write("### Income vs Spending (Scatter)")
    if "Annual Income (k$)" in data.columns and "Spending Score (1-100)" in data.columns:
        fig_sc = plot_scatter(data, "Annual Income (k$)", "Spending Score (1-100)", hue="Gender", title="Income vs Spending Score by Gender")
        st.pyplot(fig_sc)
        st.caption("Story: We can spot groups visually — clusters are visible where customers have similar income & spending.")

with eda_col2:
    st.write("### Correlation Heatmap")
    features_for_heat = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    features_for_heat = [f for f in features_for_heat if f in data.columns]
    if len(features_for_heat) >= 2:
        fig_heat = plot_heatmap(data, features_for_heat)
        st.pyplot(fig_heat)
        st.caption("Story: Correlation helps us see which features move together (e.g., age vs spending).")

    if show_pairplot:
        st.write("### Pairplot (Detailed relationships)")
        try:
            pairplot_cols = features_for_heat + (["Gender"] if "Gender" in data.columns else [])
            # drop rows with NA in selected columns to avoid pairplot errors
            sns_plot = sns.pairplot(data[pairplot_cols].dropna(), hue="Gender" if "Gender" in data.columns else None, diag_kind="kde")
            st.pyplot(sns_plot.fig)
            st.caption("Story: Pairplot gives a deeper visual check of relationships and potential cluster structure.")
        except Exception as e:
            st.warning(f"Pairplot failed: {e}")

st.markdown("---")

# -------------------------
# Preprocess for clustering
# -------------------------
st.subheader("Clustering Setup")
st.write("Choose which columns to include in the clustering model and then run K-Means / DBSCAN below.")
st.write(f"- Include Age: **{include_age}**")
st.write(f"- Include Gender (encoded): **{include_gender}**")

# Preprocess
original_df, features_df, scaled_df, scaler, used_features = preprocess(data, use_gender=include_gender, use_age=include_age)

if len(used_features) == 0:
    st.error("No numeric features available for clustering. Please enable Age or make sure dataset has required columns.")
    st.stop()

st.write("Features used for clustering:", used_features)

# -------------------------
# K-Means: Elbow & Silhouette
# -------------------------
st.markdown("### K-Means Diagnostic")
# Elbow plot uses scaled_df
try:
    fig_elbow, Ks, wcss = elbow_plot(scaled_df, used_features)
    st.pyplot(fig_elbow)
except Exception as e:
    st.warning(f"Elbow plot failed: {e}")

st.caption("Story: The Elbow method helps pick a reasonable k where adding clusters yields diminishing returns.")

# Silhouette scores
sil_scores = silhouette_scores(scaled_df, used_features)
st.write("Silhouette scores (k=2..10):", sil_scores)
st.caption("Story: Silhouette measures how well-separated clusters are. Higher is better (max 1).")

# -------------------------
# Fit selected KMeans & DBSCAN
# -------------------------
st.markdown("### Run Clustering")
# Fit KMeans on scaled features
kmeans = KMeans(n_clusters=n_clusters, init="k-means++", random_state=42)
kmeans_labels = kmeans.fit_predict(scaled_df[used_features])

# -------------------------
# FIXED PART: map labels back to original rows WITHOUT join to avoid overlapping columns
# We select original rows by the index used to create features_df (features_df was reset_index from df[features].dropna())
# So use data.loc[features_df.index] and reset_index(drop=True) to align, then add labels.
# -------------------------
data_for_clusters = data.loc[features_df.index].reset_index(drop=True).copy()
# Now add the cluster labels and later dbscan labels
data_for_clusters["Cluster"] = kmeans_labels

# DBSCAN on scaled features
dbscan = DBSCAN(eps=0.5, min_samples=5)
db_labels = dbscan.fit_predict(scaled_df[used_features])
data_for_clusters["DBSCAN_Cluster"] = db_labels

# Display cluster distribution bar chart
st.subheader("Cluster Distribution")
cd_col1, cd_col2 = st.columns([1,2])
with cd_col1:
    counts = data_for_clusters["Cluster"].value_counts().sort_index()
    fig_bar, ax_bar = plt.subplots(figsize=(4,3))
    sns.barplot(x=counts.index.astype(str), y=counts.values, palette="tab10", ax=ax_bar)
    ax_bar.set_xlabel("Cluster")
    ax_bar.set_ylabel("Number of Customers")
    ax_bar.set_title("K-Means: Customers per Cluster")
    st.pyplot(fig_bar)
    st.caption("Story: This bar chart shows how customers spread across clusters — useful for resource allocation.")

with cd_col2:
    st.write("Cluster summary (means)")
    if "Age" in data_for_clusters.columns:
        cluster_summary = data_for_clusters.groupby("Cluster")[["Age","Annual Income (k$)","Spending Score (1-100)"]].mean().round(2)
    else:
        cluster_summary = data_for_clusters.groupby("Cluster")[["Annual Income (k$)","Spending Score (1-100)"]].mean().round(2)
    st.dataframe(cluster_summary.fillna("-"))

# K-Means scatter with centroids (centroids shown in original units)
st.subheader("K-Means: Visualizing clusters with centroids")
fig_cluster = plot_cluster_scatter(data_for_clusters, scaled_df, used_features, kmeans, scaler, used_features)
st.pyplot(fig_cluster)
st.caption("""
Story: Clusters are groups of customers with similar attributes (income, spending, age, gender).  
Business meaning: One cluster may represent high-income & high-spending customers (premium), another cluster low-income & low-spending (value shoppers).
""")

# -------------------------
# DBSCAN visualization & comparison
# -------------------------
st.subheader("DBSCAN: Density-based clustering & outliers")
fig_db, ax_db = plt.subplots(figsize=(7,5))
sns.scatterplot(x=data_for_clusters["Annual Income (k$)"], y=data_for_clusters["Spending Score (1-100)"], hue=data_for_clusters["DBSCAN_Cluster"], palette="Set2", s=70, edgecolor='k', ax=ax_db)
ax_db.set_title("DBSCAN Clustering: clusters and outliers (-1 = noise)")
st.pyplot(fig_db)
st.caption("Story: DBSCAN can highlight outliers (noise) — customers that don't belong to any dense group. These may be special cases worth investigating individually.")

st.write("K-Means counts:")
st.write(data_for_clusters["Cluster"].value_counts())
st.write("DBSCAN counts (including -1 for noise):")
st.write(data_for_clusters["DBSCAN_Cluster"].value_counts())

# -------------------------
# Additional professional charts
# -------------------------
st.markdown("---")
st.subheader("Additional Professional Visuals (For Stakeholders)")

adv_col1, adv_col2 = st.columns(2)
with adv_col1:
    # Pie chart: cluster proportion
    st.write("Pie chart: Customer segments proportion (K-Means)")
    cluster_props = data_for_clusters["Cluster"].value_counts(normalize=True)
    fig_pie, ax_pie = plt.subplots(figsize=(5,4))
    ax_pie.pie(cluster_props.values, labels=[f"Cluster {i}" for i in cluster_props.index], autopct="%1.1f%%", startangle=140)
    ax_pie.set_title("Customer Segment Proportions")
    st.pyplot(fig_pie)
    st.caption("Story: Stakeholders can quickly see which segments are largest — helps prioritize marketing budgets.")

with adv_col2:
    # Average spending per gender bar chart
    if "Gender" in data_for_clusters.columns and "Spending Score (1-100)" in data_for_clusters.columns:
        st.write("Avg Spending Score by Gender")
        avg_spend_gender = data_for_clusters.groupby("Gender")["Spending Score (1-100)"].mean().sort_values()
        fig_g, ax_g = plt.subplots(figsize=(5,4))
        sns.barplot(x=avg_spend_gender.index, y=avg_spend_gender.values, ax=ax_g)
        ax_g.set_ylabel("Avg Spending Score")
        ax_g.set_title("Average Spending Score by Gender")
        st.pyplot(fig_g)
        st.caption("Story: This helps decide whether gender-specific campaigns may be effective.")

# Extra: Average Income & Spending per cluster side-by-side bar chart
st.markdown("#### Cluster Comparison — Avg Income & Avg Spending")
cluster_comp = data_for_clusters.groupby("Cluster")[["Annual Income (k$)","Spending Score (1-100)"]].mean().reset_index()
fig_cmp, ax_cmp = plt.subplots(figsize=(8,4))
width = 0.35
x = np.arange(len(cluster_comp["Cluster"]))
ax_cmp.bar(x - width/2, cluster_comp["Annual Income (k$)"], width, label='Avg Income (k$)')
ax_cmp.bar(x + width/2, cluster_comp["Spending Score (1-100)"], width, label='Avg Spending Score')
ax_cmp.set_xticks(x)
ax_cmp.set_xticklabels(cluster_comp["Cluster"].astype(str))
ax_cmp.set_xlabel("Cluster")
ax_cmp.set_title("Average Income and Spending by Cluster")
ax_cmp.legend()
st.pyplot(fig_cmp)
st.caption("Story: Side-by-side comparison makes it easy to spot which clusters have high income but low spending, or vice versa.")

# -------------------------
# Insights & Recommendations
# -------------------------
st.markdown("---")
st.subheader("📌 Final Insights & Business Recommendations")
st.markdown("""
Below are actionable insights you can include in presentations to stakeholders or recruiters:

- **Segment Profiles:** Use the cluster summary table to label clusters (e.g., 'Premium Loyalists', 'Budget Shoppers', 'Occasional High Spenders').  
- **Targeted Marketing:** Prioritize the largest high-spend clusters for loyalty programs and VIP offers.  
- **Store Layout & Inventory:** Place items appealing to high-spend clusters in premium store locations.  
- **Outlier Investigation:** DBSCAN's noise points may be VIP or unusual shoppers — analyze their behavior individually.  
- **A/B Tests:** Run targeted campaigns for a small cluster and measure uplift before scaling expenditure.
""")

# -------------------------
# Export options
# -------------------------
st.markdown("---")
st.subheader("Export & Next Steps")
export_col1, export_col2 = st.columns([1,2])
with export_col1:
    st.write("Download annotated cluster assignments:")
    csv = data_for_clusters.to_csv(index=False).encode('utf-8')
    st.download_button("Download CSV with clusters", csv, "mall_customers_with_clusters.csv", "text/csv")

with export_col2:
    st.write("What you can do next:")
    st.write("- Add additional features (purchase count, visit frequency) to refine clusters.")
    st.write("- Save model objects or pipeline for production use (joblib).")
    st.write("- Embed this app on a small VM or Streamlit-sharing for public linking.")