import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.model_selection import train_test_split

# Page Configuration
st.set_page_config(page_title="K-Means Clustering Lab", layout="wide")
sns.set_theme(style="whitegrid")

st.title("🧪 K-Means Clustering Interactive Lab")
st.markdown("""
This application implements a complete K-Means clustering pipeline:
1. **PreProcessing** | 2. **EDA** | 3. **Split** | 4. **K-Selection** | 5. **Modeling** | 6. **Evaluation**
""")

st.sidebar.header("Dataset Selection")
dataset_choice = st.sidebar.selectbox("Choose Dataset", [
    "Dummy Data", 
    "Driver Data",
    "Indonesia Tourism (Destinations)", 
    "Indonesia Tourism (Ratings)", 
    "Indonesia Tourism (Packages)"
])

if dataset_choice == "Dummy Data":
    n_samples = st.sidebar.slider("Number of Samples", 500, 2000, 1000)
    seed = st.sidebar.number_input("Random Seed", 0, 1000, 42)
else:
    st.sidebar.info(f"Using local file for {dataset_choice}...")
    seed = 42

# --- Step 0 & 1: Data Generation & Preprocessing ---
@st.cache_data
def load_data(choice, n=1000, s=42):
    if choice == "Dummy Data":
        np.random.seed(s)
        data1 = np.random.normal(loc=[20, 30], scale=[5, 5], size=(int(n*0.25), 2))
        data2 = np.random.normal(loc=[60, 70], scale=[10, 10], size=(int(n*0.30), 2))
        data3 = np.random.normal(loc=[40, 50], scale=[8, 8], size=(int(n*0.45), 2))
        X_raw = np.vstack([data1, data2, data3])
        df = pd.DataFrame(X_raw, columns=['Annual Income (k$)', 'Spending Score (1-100)'])
        features = ['Annual Income (k$)', 'Spending Score (1-100)']
    elif choice == "Driver Data":
        df = pd.read_csv("driver-data.csv")
        features = ['mean_dist_day', 'mean_over_speed_perc']
    elif choice == "Indonesia Tourism (Destinations)":
        df = pd.read_csv("tourism_with_id.csv")
        df = df[['Place_Name', 'Category', 'City', 'Price', 'Rating', 'Lat', 'Long']].dropna()
        features = ['Price', 'Rating', 'Lat', 'Long']
    elif choice == "Indonesia Tourism (Ratings)":
        # Clustering users based on place ratings
        df_raw = pd.read_csv("tourism_rating.csv")
        # To avoid massive matrix, we limit to first 1000 users or a sample
        df_pivot = df_raw.pivot_table(index='User_Id', columns='Place_Id', values='Place_Ratings').fillna(0)
        df = df_pivot.reset_index()
        features = df_pivot.columns.tolist()
    elif choice == "Indonesia Tourism (Packages)":
        df = pd.read_csv("package_tourism.csv")
        # Convert city to dummy variables for clustering
        df_dummies = pd.get_dummies(df['City'], prefix='City')
        df = pd.concat([df, df_dummies], axis=1)
        features = df_dummies.columns.tolist()
    
    # Preprocessing
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[features])
    return df, X_scaled, features

try:
    if dataset_choice == "Dummy Data":
        df, X_scaled, features = load_data(dataset_choice, n_samples, seed)
    else:
        df, X_scaled, features = load_data(dataset_choice)
except Exception as e:
    st.error(f"Error processing {dataset_choice}: {e}")
    st.info("Ensure the CSV files are in the current directory.")
    st.stop()

# --- Layout: Tabs for each stage ---
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1. PreProcessing", "2. EDA", "3. Split", "4. K-Selection", "5. Modeling", "6. Evaluation"
])

# 1. PreProcessing Tab
with tab1:
    st.header("Step 1: Data PreProcessing")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Raw Data (First 5 Rows)")
        st.write(df.head())
    with col2:
        st.subheader("Scaled Data (StandardScaler)")
        st.write(pd.DataFrame(X_scaled, columns=features).head())
    st.info("Data has been standardized to mean=0 and variance=1.")

# 2. EDA Tab
with tab2:
    st.header("Step 2: Exploratory Data Analysis")
    
    if dataset_choice == "Dummy Data":
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        sns.histplot(df['Annual Income (k$)'], kde=True, color='blue', ax=ax[0])
        ax[0].set_title('Distribution of Annual Income')
        sns.histplot(df['Spending Score (1-100)'], kde=True, color='red', ax=ax[1])
        ax[1].set_title('Distribution of Spending Score')
        st.pyplot(fig)
        
        st.subheader("Initial Scatter Plot")
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        sns.scatterplot(data=df, x='Annual Income (k$)', y='Spending Score (1-100)', ax=ax2)
        st.pyplot(fig2)
    elif dataset_choice == "Driver Data":
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        sns.histplot(df['mean_dist_day'], kde=True, color='blue', ax=ax[0])
        ax[0].set_title('Distribution of Mean Distance per Day')
        sns.histplot(df['mean_over_speed_perc'], kde=True, color='red', ax=ax[1])
        ax[1].set_title('Distribution of Over Speed Percentage')
        st.pyplot(fig)
        
        st.subheader("Initial Scatter Plot (Driving Behavior)")
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        sns.scatterplot(data=df, x='mean_dist_day', y='mean_over_speed_perc', ax=ax2)
        ax2.set_xlabel("Mean Distance Day")
        ax2.set_ylabel("Mean Over Speed %")
        st.pyplot(fig2)
    elif dataset_choice == "Indonesia Tourism (Destinations)":
        st.subheader("Feature Distributions")
        fig, ax = plt.subplots(2, 2, figsize=(12, 10))
        sns.histplot(df['Price'], kde=True, color='green', ax=ax[0, 0])
        sns.histplot(df['Rating'], kde=True, color='orange', ax=ax[0, 1])
        sns.histplot(df['Lat'], kde=True, color='blue', ax=ax[1, 0])
        sns.histplot(df['Long'], kde=True, color='purple', ax=ax[1, 1])
        st.pyplot(fig)
        
        st.subheader("Spatial Distribution (Coordinates)")
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        sns.scatterplot(data=df, x='Long', y='Lat', hue='City', ax=ax2)
        ax2.set_title("Tourist Destinations by Coordinates")
        st.pyplot(fig2)
    elif dataset_choice == "Indonesia Tourism (Ratings)":
        st.subheader("Rating Distribution per Place (Subset)")
        # Show average rating per place
        df_ratings = pd.read_csv("tourism_rating.csv")
        avg_ratings = df_ratings.groupby('Place_Id')['Place_Ratings'].mean()
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.histplot(avg_ratings, bins=10, kde=True, color='gold')
        ax.set_title("Average Ratings Distribution")
        st.pyplot(fig)
    elif dataset_choice == "Indonesia Tourism (Packages)":
        st.subheader("Packages per City")
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.countplot(data=df, x='City', palette='coolwarm', ax=ax)
        ax.set_title("Number of Packages by City")
        st.pyplot(fig)

# 3. Split Tab
with tab3:
    st.header("Step 3: Train/Test Split")
    test_size = st.slider("Test Size Ratio", 0.1, 0.5, 0.2)
    X_train, X_test = train_test_split(X_scaled, test_size=test_size, random_state=seed)
    st.write(f"Training Samples: {X_train.shape[0]}")
    st.write(f"Testing Samples: {X_test.shape[0]}")
    st.success("Dataset successfully split!")

# 4. K-Selection Tab (Elbow Method)
with tab4:
    st.header("Step 4: Optimal K Selection")
    k_max = st.slider("Max K for Elbow Method", 5, 15, 10)
    
    wcss = []
    for k in range(1, k_max + 1):
        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=seed, n_init=10)
        kmeans.fit(X_train)
        wcss.append(kmeans.inertia_)
    
    fig_elbow, ax_elbow = plt.subplots(figsize=(8, 5))
    ax_elbow.plot(range(1, k_max + 1), wcss, marker='o', linestyle='--')
    ax_elbow.set_title('Elbow Method (WCSS)')
    ax_elbow.set_xlabel('Number of Clusters (k)')
    ax_elbow.set_ylabel('Inertia')
    st.pyplot(fig_elbow)
    st.markdown("Look for the 'elbow' point where the inertia starts decreasing more slowly.")

# 5. Modeling Tab
with tab5:
    st.header("Step 5: K-Means Modeling")
    k_selected = st.number_input("Select number of clusters (k)", 1, 10, 3)
    
    kmeans_final = KMeans(n_clusters=k_selected, init='k-means++', random_state=seed, n_init=10)
    kmeans_final.fit(X_train)
    
    train_clusters = kmeans_final.predict(X_train)
    test_clusters = kmeans_final.predict(X_test)
    
    st.success(f"Model trained with k={k_selected}")
    
    col_res1, col_res2 = st.columns(2)
    with col_res1:
        st.subheader("Training Set clusters")
        fig_train, ax_train = plt.subplots()
        # Use first two features for visualization if multidimensional
        sns.scatterplot(x=X_train[:, 0], y=X_train[:, 1], hue=train_clusters, palette='viridis', ax=ax_train)
        ax_train.scatter(kmeans_final.cluster_centers_[:, 0], kmeans_final.cluster_centers_[:, 1], s=200, c='red', marker='X')
        ax_train.set_xlabel(features[0])
        ax_train.set_ylabel(features[1])
        st.pyplot(fig_train)
    with col_res2:
        st.subheader("Test Set clusters")
        fig_test, ax_test = plt.subplots()
        sns.scatterplot(x=X_test[:, 0], y=X_test[:, 1], hue=test_clusters, palette='viridis', ax=ax_test)
        ax_test.scatter(kmeans_final.cluster_centers_[:, 0], kmeans_final.cluster_centers_[:, 1], s=200, c='red', marker='X')
        ax_test.set_xlabel(features[0])
        ax_test.set_ylabel(features[1])
        st.pyplot(fig_test)

# 6. Evaluation Tab
with tab6:
    st.header("Step 6: Model Evaluation")
    unique_labels = np.unique(test_clusters)
    if k_selected > 1 and len(unique_labels) > 1:
        sil = silhouette_score(X_test, test_clusters)
        db = davies_bouldin_score(X_test, test_clusters)
        
        m_col1, m_col2 = st.columns(2)
        m_col1.metric("Silhouette Score", f"{sil:.4f}")
        m_col2.metric("Davies-Bouldin Index", f"{db:.4f}")
        
        st.markdown("""
        - **Silhouette Score**: Higher is better (closer to 1).
        - **Davies-Bouldin Index**: Lower is better (closer to 0).
        """)
    elif k_selected > 1:
        st.warning("Only one cluster was identified in the test set. Evaluation metrics require at least 2 clusters.")
        st.info("This can happen if the test set is too small or if all points are assigned to the same centroid.")
    else:
        st.warning("Clustering with k=1 cannot be evaluated with these metrics.")
