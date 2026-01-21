import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.model_selection import train_test_split
import os

# Set aesthetic style
sns.set_theme(style="whitegrid")

# 0. Generate Dummy Dataset
print("Generating dummy dataset...")
np.random.seed(42)
n_samples = 1000

# Create clusters manually to ensure K-Means has something to find
data1 = np.random.normal(loc=[20, 30], scale=[5, 5], size=(250, 2))
data2 = np.random.normal(loc=[60, 70], scale=[10, 10], size=(300, 2))
data3 = np.random.normal(loc=[40, 50], scale=[8, 8], size=(450, 2))

X_raw = np.vstack([data1, data2, data3])
df = pd.DataFrame(X_raw, columns=['Annual Income (k$)', 'Spending Score (1-100)'])

# 1. PreProcessing
print("Step 1: PreProcessing...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)
df_scaled = pd.DataFrame(X_scaled, columns=df.columns)

# 2. EDA (Exploratory Data Analysis)
print("Step 2: EDA...")
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
sns.histplot(df['Annual Income (k$)'], kde=True, color='blue')
plt.title('Distribution of Annual Income')

plt.subplot(1, 2, 2)
sns.histplot(df['Spending Score (1-100)'], kde=True, color='red')
plt.title('Distribution of Spending Score')

plt.tight_layout()
plt.savefig('eda_distributions.png')
plt.close()

plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='Annual Income (k$)', y='Spending Score (1-100)')
plt.title('Raw Data Scatter Plot')
plt.savefig('eda_scatter.png')
plt.close()

# 3. Split Dataset
print("Step 3: Train/Test Split...")
X_train, X_test = train_test_split(df_scaled, test_size=0.2, random_state=42)

# 4. Determine Optimal K (Elbow Method)
print("Step 4: Finding Optimal K...")
wcss = []
k_range = range(1, 11)
for k in k_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_train)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(k_range, wcss, marker='o', linestyle='--')
plt.title('Elbow Method')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('WCSS')
plt.savefig('elbow_method.png')
plt.close()

# 5. Modeling with K-Means
print("Step 5: Modeling...")
# Based on visual inspection of Elbow (custom logic for dummy data often points to 3)
optimal_k = 3 
kmeans_final = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
kmeans_final.fit(X_train)

# Predict for both sets
train_clusters = kmeans_final.predict(X_train)
test_clusters = kmeans_final.predict(X_test)

# 6. Evaluation
print("Step 6: Evaluation...")
sil_score = silhouette_score(X_test, test_clusters)
db_index = davies_bouldin_score(X_test, test_clusters)

print(f"Silhouette Score: {sil_score:.4f}")
print(f"Davies-Bouldin Index: {db_index:.4f}")

# Visualize Results
plt.figure(figsize=(10, 7))
sns.scatterplot(x=X_test.iloc[:, 0], y=X_test.iloc[:, 1], hue=test_clusters, palette='viridis', marker='o')
plt.scatter(kmeans_final.cluster_centers_[:, 0], kmeans_final.cluster_centers_[:, 1], 
            s=300, c='red', label='Centroids', marker='X')
plt.title(f'K-Means Clustering (k={optimal_k}) on Test Set')
plt.legend()
plt.savefig('kmeans_results.png')
plt.close()

print("Process completed. Visualizations saved as PNG files.")
