import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

st.set_page_config(page_title="Customer Segmentation App")
st.title("🛍️ Customer Segmentation App")
st.write("This app groups mall customers using K-Means Clustering")

df = pd.read_csv("Mall_Customers.csv")
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X)

st.subheader("Dataset Preview")
st.dataframe(df.head())

st.subheader("Customer Groups Graph")
fig, ax = plt.subplots()
for cluster in range(5):
    data = df[df["Cluster"] == cluster]
    ax.scatter(data["Annual Income (k$)"], data["Spending Score (1-100)"], label=f"Cluster {cluster}")
ax.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=200, c='black', marker='X', label='Centroid')
ax.set_xlabel("Annual Income (k$)")
ax.set_ylabel("Spending Score (1-100)")
ax.legend()
ax.grid(True)
st.pyplot(fig)

st.subheader("🔮 Predict Your Customer Segment")
income = st.slider("Select Annual Income (k$)", 15, 140, 50)
spending = st.slider("Select Spending Score (1-100)", 1, 100, 50)

if st.button("Predict Segment"):
    prediction = kmeans.predict([[income, spending]])[0]
    cluster_data = df[df["Cluster"] == prediction]
    avg_income = cluster_data["Annual Income (k$)"].mean()
    avg_spending = cluster_data["Spending Score (1-100)"].mean()
    st.success(f"You belong to Cluster {prediction}")
    if avg_income > 70 and avg_spending > 60:
        st.write("**Premium Customer:** High Income, High Spending - Give VIP offers!")
    elif avg_income > 70 and avg_spending < 40:
        st.write("**Careful Rich Customer:** High Income, Low Spending - Need attractive offers!")
    elif avg_income < 40 and avg_spending > 60:
        st.write("**Impulsive Customer:** Low Income, High Spending - Give discounts!")
    elif avg_income < 40 and avg_spending < 40:
        st.write("**Budget Customer:** Low Income, Low Spending - Budget friendly products!")
    else:
        st.write("**Average Customer:** Medium Income, Medium Spending - Regular offers!")