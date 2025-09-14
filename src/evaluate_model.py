from sklearn.metrics import silhouette_score,calinski_harabasz_score


def evaluate_model(df_umap, labels):
    """
    Evaluates clustering performance with Silhouette score and Calinski Harabasz score
    
    Parameters:
    - df_umap (pd.DataFrame): DataFrame containing UMAP reduced features
    - labels (numpy.ndarray): Cluster labels
    
    Returns:
    - None
    """
    sil_score = silhouette_score(df_umap, labels)
    calinski_score = calinski_harabasz_score(df_umap, labels)

    print(f"Silhouette Score: {sil_score}")  
    print(f'Calinski Harabasz Score:{calinski_score}')
