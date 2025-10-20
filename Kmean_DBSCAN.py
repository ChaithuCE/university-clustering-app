import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

def load_and_preprocess_data(input_df=None):
    # Allow direct input, else fallback to default Excel file
    if input_df is not None:
        df = input_df.copy()
    else:
        df = pd.read_excel("University_Clustering.xlsx")
    features = ['SAT', 'Top10', 'Accept', 'SFRatio', 'Expenses', 'GradRate']
    X = df[features]
    # Basic preprocessing
    X = X.fillna(X.mean())
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return df, X_scaled, features

def run_kmeans_clustering(input_df=None):
    df, X_scaled, features = load_and_preprocess_data(input_df)
    kmeans = KMeans(n_clusters=3, random_state=42)
    clusters = kmeans.fit_predict(X_scaled)
    df['KMeans_Cluster'] = clusters
    # If coming from upload, return only names and clusters for clarity
    if input_df is not None:
        id_col = df.columns[0]  # Adjust if you want a specific index/name column
        return df[[id_col, 'KMeans_Cluster']]
    silhouette = silhouette_score(X_scaled, clusters)
    db_index = davies_bouldin_score(X_scaled, clusters)
    ch_index = calinski_harabasz_score(X_scaled, clusters)
    return {
        'silhouette_score': silhouette,
        'davies_bouldin_index': db_index,
        'calinski_harabasz_index': ch_index,
        'cluster_counts': df['KMeans_Cluster'].value_counts().to_dict()
    }

def run_dbscan_clustering(input_df=None):
    df, X_scaled, features = load_and_preprocess_data(input_df)
    dbscan = DBSCAN(eps=4.4, min_samples=5)
    clusters = dbscan.fit_predict(X_scaled)
    df['DBSCAN_Cluster'] = clusters
    mask = clusters != -1
    if np.unique(clusters[mask]).size > 1:
        silhouette = silhouette_score(X_scaled[mask], clusters[mask])
        db_index = davies_bouldin_score(X_scaled[mask], clusters[mask])
        ch_index = calinski_harabasz_score(X_scaled[mask], clusters[mask])
    else:
        silhouette = np.nan
        db_index = np.nan
        ch_index = np.nan
    if input_df is not None:
        id_col = df.columns[0]
        return df[[id_col, 'DBSCAN_Cluster']]
    return {
        'silhouette_score': silhouette,
        'davies_bouldin_index': db_index,
        'calinski_harabasz_index': ch_index,
        'cluster_counts': df['DBSCAN_Cluster'].value_counts().to_dict(),
        'noise_points': list(df[clusters == -1].index)
    }

def run_agglomerative_clustering(input_df=None):
    df, X_scaled, features = load_and_preprocess_data(input_df)
    agglo = AgglomerativeClustering(n_clusters=2, linkage='ward', metric='euclidean')
    clusters = agglo.fit_predict(X_scaled)
    df['Agglomerative_Cluster'] = clusters
    if input_df is not None:
        id_col = df.columns[0]
        return df[[id_col, 'Agglomerative_Cluster']]
    silhouette = silhouette_score(X_scaled, clusters)
    db_index = davies_bouldin_score(X_scaled, clusters)
    ch_index = calinski_harabasz_score(X_scaled, clusters)
    return {
        'silhouette_score': silhouette,
        'davies_bouldin_index': db_index,
        'calinski_harabasz_index': ch_index,
        'cluster_counts': df['Agglomerative_Cluster'].value_counts().to_dict()
    }

def evaluate_all_models():
    results = {
        'kmeans': run_kmeans_clustering(),
        'dbscan': run_dbscan_clustering(),
        'agglomerative': run_agglomerative_clustering()
    }
    return results

# Optional for stand-alone testing
if __name__ == "__main__":
    print("KMeans results:", run_kmeans_clustering())
    print("DBSCAN results:", run_dbscan_clustering())
    print("Agglomerative results:", run_agglomerative_clustering())

def run_dbscan_clustering(input_df=None):
    df, X_scaled, features = load_and_preprocess_data(input_df)
    dbscan = DBSCAN(eps=4.4, min_samples=5)
    clusters = dbscan.fit_predict(X_scaled)
    df['DBSCAN_Cluster'] = clusters
    if input_df is not None:
        id_col = df.columns[0]  # or use your known unique column
        return df[[id_col, 'DBSCAN_Cluster']]
    # (Remove old JSON return for web uploading)
    # ...snip...

def run_agglomerative_clustering(input_df=None):
    df, X_scaled, features = load_and_preprocess_data(input_df)
    agglo = AgglomerativeClustering(n_clusters=2, linkage='ward', metric='euclidean')
    clusters = agglo.fit_predict(X_scaled)
    df['Agglomerative_Cluster'] = clusters
    if input_df is not None:
        id_col = df.columns[0]
        return df[[id_col, 'Agglomerative_Cluster']]
    # (Remove old JSON return for web uploading)
    # ...snip...
