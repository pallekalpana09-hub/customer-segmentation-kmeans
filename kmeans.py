import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# -----------------------------
# SAMPLE DATA (Customer Data)
# You can replace with CSV later
# -----------------------------
data = {
    "Annual Income (k$)": [15, 16, 17, 18, 19, 20, 85, 86, 87, 88, 89, 90],
    "Spending Score":     [39, 81, 6, 77, 40, 76, 55, 60, 65, 70, 75, 80]
}

df = pd.DataFrame(data)

# -----------------------------
# FIND OPTIMAL CLUSTERS (K = 3 for simplicity)
# -----------------------------
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(df)

# -----------------------------
# CENTROIDS
# -----------------------------
centroids = kmeans.cluster_centers_

# -----------------------------
# PLOT GRAPH
# -----------------------------
plt.figure(figsize=(8,5))

# Cluster 0,1,2
plt.scatter(df[df["Cluster"] == 0]["Annual Income (k$)"],
            df[df["Cluster"] == 0]["Spending Score"],
            label="Cluster 0")

plt.scatter(df[df["Cluster"] == 1]["Annual Income (k$)"],
            df[df["Cluster"] == 1]["Spending Score"],
            label="Cluster 1")

plt.scatter(df[df["Cluster"] == 2]["Annual Income (k$)"],
            df[df["Cluster"] == 2]["Spending Score"],
            label="Cluster 2")

# Centroids (big yellow stars)
plt.scatter(centroids[:,0], centroids[:,1],
            s=300, c='yellow', marker='*', label='Centroids')

plt.title("Customer Segmentation using K-Means")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score")
plt.legend()
plt.show()