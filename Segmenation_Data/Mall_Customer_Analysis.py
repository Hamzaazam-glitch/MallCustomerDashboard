#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import sklearn
import warnings 
warnings.filterwarnings("ignore")


# In[2]:


data = pd.read_csv("Mall_Customers.csv")
data


# In[3]:


data.info()


# In[4]:


data.describe()


# In[5]:


data.isna().sum()


# In[6]:


data.duplicated().sum()


# In[7]:


plt.figure(figsize=(14,5))
plt.subplot(1,2,1)
sns.histplot(data["Annual Income (k$)"],
            bins=20,
            color="skyblue",
            kde=True)
plt.title("Distribution of Annual Income")

plt.subplot(1,2,2)
sns.boxplot(y=data["Spending Score (1-100)"],color="Lightgreen")
plt.title("Boxplot of Spending Score")
plt.show()


# In[8]:


plt.figure(figsize=(8,5))
sns.scatterplot(x=data["Annual Income (k$)"], 
                y=data["Spending Score (1-100)"], 
                hue=data["Gender"], palette="Set1")
plt.title("Scatter plot: Income vs Spending Score")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.show()


# In[9]:


sns.pairplot(data, 
             vars=["Annual Income (k$)", "Spending Score (1-100)"], 
             hue="Gender", 
             palette="Set2",
             diag_kind="kde")

plt.suptitle("Spending Pattern by Gender", y=1.02)
plt.show()


# In[10]:


from sklearn.preprocessing import StandardScaler


# In[11]:


Scaling_features = ["Annual Income (k$)", "Spending Score (1-100)"]
scaler = StandardScaler()

# FIX: Create a separate variable for scaled data instead of overwriting original 'data'
data_scaled = scaler.fit_transform(data[Scaling_features])
data_scaled_df = pd.DataFrame(data_scaled, columns=Scaling_features)
data_scaled_df.head() 


# In[12]:


from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# In[13]:


wcss = []

for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
    # FIX: Use scaled data for fitting
    kmeans.fit(data_scaled_df)
    wcss.append(kmeans.inertia_)


# In[14]:


plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), wcss, marker='o')
plt.title('Elbow Method for Optimal K')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('WCSS')
plt.show()


# In[15]:


for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
    # FIX: Use scaled data for fitting
    cluster_labels = kmeans.fit_predict(data_scaled_df)
    score = silhouette_score(data_scaled_df, cluster_labels)
    print(f"For k = {k}, Silhouette Score = {score:.3f}")


# In[23]:


kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
# FIX: Use scaled data for fitting, but save cluster labels to original 'data'
data['Cluster'] = kmeans.fit_predict(data_scaled_df)

plt.figure(figsize=(8, 6))
plt.scatter(
    data["Annual Income (k$)"],
    data["Spending Score (1-100)"],
    c=data['Cluster'],
    cmap='rainbow',
    s=60,
    edgecolor='black'
)

# FIX: Inverse transform centroids to plot them on actual scale
centroids_actual = scaler.inverse_transform(kmeans.cluster_centers_)
plt.scatter(
    centroids_actual[:, 0],
    centroids_actual[:, 1],
    s=200,
    c='black',
    marker='X',
    label='Centroids'
)

plt.title('Customer Segments (K = 5)')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()
plt.show()


# In[24]:


print(data["Cluster"].value_counts())
print("Number of Customer in each cluster:")


# In[27]:


plt.figure(figsize=(8,6))
sns.scatterplot(
    x=data["Annual Income (k$)"],
    y=data["Spending Score (1-100)"],
    hue=data["Cluster"],
    palette="Set1",
    s=70,
    edgecolor="black"
)

# FIX: Use actual centroids for text labels
for i, (x, y) in enumerate(centroids_actual):
    plt.text(x, y, f"Cluster {i}", fontsize=12, fontweight='bold', color='black')

plt.title("Customer Segments Visualization (K = 5)")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend(title="Cluster")
plt.show()


cluster_summary = data.groupby('Cluster')[["Annual Income (k$)", "Spending Score (1-100)"]].mean().round(2)
print("Average Annual Income and Spending Score by Cluster:")
print(cluster_summary)


# In[28]:


from sklearn.cluster import DBSCAN


# In[29]:


# FIX: Adjusted eps for scaled data
dbscan = DBSCAN(eps=0.35, min_samples=5)
data["DBSCAN_Cluster"] = dbscan.fit_predict(data_scaled_df)

plt.figure(figsize=(8,6))
sns.scatterplot(
    x=data["Annual Income (k$)"],
    y=data["Spending Score (1-100)"],
    hue=data["DBSCAN_Cluster"],
    palette="Set2",
    s=70,
    edgecolor="black"
)
plt.title("DBSCAN Clustering Visualization")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend(title="DBSCAN Cluster")
plt.show()

print("K-Means Cluster Counts:")
print(data["Cluster"].value_counts())
print("\nDBSCAN Cluster Counts:")
print(data["DBSCAN_Cluster"].value_counts())


data
# %%
