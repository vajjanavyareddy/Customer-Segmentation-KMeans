import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="Customer Segmentation | K-Means",
    layout="wide"
)

# -------------------------------------------------
# CUSTOM CSS (CARDS + CLEAN UI)
# -------------------------------------------------
st.markdown("""
<style>
.card {
    padding: 20px;
    border-radius: 15px;
    background-color: #f8f9fa;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.05);
    margin-bottom: 20px;
}

.orange-card {
    padding: 20px;
    border-radius: 15px;
    background: linear-gradient(135deg, #ff9800, #ffb74d);
    color: white;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.15);
    text-align: center;
}

.orange-card h2 {
    margin: 0;
    font-size: 28px;
}

.orange-card p {
    margin: 5px 0 0;
    font-size: 16px;
    font-weight: 500;
}
</style>
""", unsafe_allow_html=True)


# -------------------------------------------------
# TITLE
# -------------------------------------------------
st.markdown(
    "<h1 style='text-align:center;'>📊 Customer Segmentation using K-Means</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align:center;color:gray;'>End-to-End Clustering Analysis & Business Insights</p>",
    unsafe_allow_html=True
)

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------
st.sidebar.title("⚙️ Configuration")
k = st.sidebar.slider("Number of Clusters (K)", 2, 10, 5)

# -------------------------------------------------
# TASK 1: DATA EXPLORATION
# -------------------------------------------------
st.header("🔹 Data Exploration")

df = pd.read_csv("Wholesale_customers_data.csv")

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown(f"""
    <div class="orange-card">
        <h2>{df.shape[0]}</h2>
        <p>Total Customers</p>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="orange-card">
        <h2>{df.shape[1]}</h2>
        <p>Total Features</p>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="orange-card">
        <h2>{df.isnull().sum().sum()}</h2>
        <p>Missing Values</p>
    </div>
    """, unsafe_allow_html=True)


# -------------------------------------------------
# TASK 2: FEATURE SELECTION
# -------------------------------------------------
st.header("🔹 Feature Selection")

X = df.drop(columns=["Channel", "Region"])

st.markdown("<div class='card'>", unsafe_allow_html=True)
st.markdown("<div class='card-title'>Selected Features</div>", unsafe_allow_html=True)
st.write(list(X.columns))
st.markdown("<div class='card-text'>These features directly represent customer purchasing behavior.</div>", unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)

# -------------------------------------------------
# TASK 3: DATA PREPARATION
# -------------------------------------------------
st.header("🔹 Data Preparation")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

st.success("✔ Features standardized so all variables contribute equally to distance calculation.")

# -------------------------------------------------
# TASK 4 & 5: ELBOW METHOD
# -------------------------------------------------
st.header("🔹 Optimal Cluster Identification")

wcss = []
for i in range(1, 11):
    km = KMeans(n_clusters=i, init="k-means++", random_state=42)
    km.fit(X_scaled)
    wcss.append(km.inertia_)

fig1, ax1 = plt.subplots()
ax1.plot(range(1, 11), wcss, marker="o")
ax1.set_xlabel("Number of Clusters (K)")
ax1.set_ylabel("WCSS")
ax1.set_title("Elbow Method")
st.pyplot(fig1)

st.info(f"📌 Selected K = {k} for balanced compactness and interpretability")

# -------------------------------------------------
# TASK 6: CLUSTER ASSIGNMENT
# -------------------------------------------------
st.header("🔹 Cluster Assignment")

kmeans = KMeans(n_clusters=k, init="k-means++", random_state=42)
df["Cluster"] = kmeans.fit_predict(X_scaled)

st.markdown("<div class='card'>", unsafe_allow_html=True)
st.markdown("<div class='card-title'>Clustered Dataset</div>", unsafe_allow_html=True)
st.dataframe(df.head())
st.markdown("</div>", unsafe_allow_html=True)

# -------------------------------------------------
# TASK 7: CLUSTER VISUALIZATION
# -------------------------------------------------
st.header("🔹 Cluster Visualization")

fig2, ax2 = plt.subplots(figsize=(8,6))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
          '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

for i in range(k):
    ax2.scatter(
        X_scaled[df["Cluster"] == i, 2],
        X_scaled[df["Cluster"] == i, 4],
        s=80,
        color=colors[i],
        label=f"Cluster {i}"
    )

ax2.scatter(
    kmeans.cluster_centers_[:,2],
    kmeans.cluster_centers_[:,4],
    s=300,
    c="gold",
    edgecolors="black",
    label="Centroids"
)

ax2.set_xlabel("Grocery (scaled)")
ax2.set_ylabel("Detergents_Paper (scaled)")
ax2.set_title("Customer Segments")
ax2.legend()
st.pyplot(fig2)

# -------------------------------------------------
# TASK 8: CLUSTER PROFILING
# -------------------------------------------------
st.header("🔹 Cluster Profiling")

profile = df.groupby("Cluster").mean()

st.markdown("<div class='card'>", unsafe_allow_html=True)
st.markdown("<div class='card-title'>Average Spending per Cluster</div>", unsafe_allow_html=True)
st.dataframe(profile)
st.markdown("</div>", unsafe_allow_html=True)

# -------------------------------------------------
# TASK 9: BUSINESS INSIGHTS
# -------------------------------------------------
st.header("🔹 Business Insight Generation")

for i in range(k):
    row = profile.loc[i]
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown(f"<div class='card-title'>Cluster {i}</div>", unsafe_allow_html=True)

    if row["Grocery"] > row.mean():
        st.write("🛒 **Retail-focused customers** → Bulk discounts & inventory prioritization")
    elif row["Fresh"] > row.mean():
        st.write("🥗 **HoReCa segment** → Subscription-based supply contracts")
    elif row.mean() < profile.mean().mean():
        st.write("💰 **Price-sensitive customers** → Promotions & loyalty programs")
    else:
        st.write("⭐ **Premium customers** → Personalized pricing & exclusive offers")

    st.markdown("</div>", unsafe_allow_html=True)

# -------------------------------------------------
# TASK 10: STABILITY & LIMITATIONS
# -------------------------------------------------
st.header("🔹 Stability & Limitations")

kmeans_alt = KMeans(n_clusters=k, init="k-means++", random_state=99)
df["Cluster_Alt"] = kmeans_alt.fit_predict(X_scaled)

st.markdown("<div class='card'>", unsafe_allow_html=True)
st.markdown("<div class='card-title'>Cluster Stability Check</div>", unsafe_allow_html=True)
st.dataframe(pd.crosstab(df["Cluster"], df["Cluster_Alt"]))
st.markdown("</div>", unsafe_allow_html=True)

st.warning("""
**Limitations of K-Means**
• Sensitive to outliers  
• Requires predefined K  
• Assumes spherical clusters  
""")

st.success("✅ Customer Segmentation Pipeline Completed Successfully!")
