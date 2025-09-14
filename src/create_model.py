import pickle
import pandas as pd
from umap.umap_ import UMAP
from sklearn.cluster import KMeans

from src import configuration as config


def dim_reduction_umap(df_concat):
    """
    Dimension reduction with UMAP and store the model

    Parameters:
    - df_concat (pd.Dataframe): Dataframe with numeric and categorical features

    Returns:
    - umap_array (numpy.ndarray): Bidimensional array of UMAP-reduced data.
    """
    umap = UMAP(random_state=42)
    umap_array = umap.fit_transform(df_concat)

    with open(f'{config.DataConfig.models_path}/umap_model.pkl', 'wb') as file:
        pickle.dump(umap, file)
    
    return umap_array

def kmeans_clustering(umap_array):
    """
    Train KMeans on umap-transformed features and store the model
    Parameters:
    - umap_array (numpy.ndarray): Bidimensional array of UMAP-reduced data

    Returns:
    - df_umap (pd.DataFrame): DataFrame containing UMAP components

    - labels (numpy.ndarray): Cluster labels assigned by KMeans for each sample
    """
    df_umap = pd.DataFrame(umap_array, columns=['UMAP1', 'UMAP2'])
    kmeans = KMeans(n_clusters=4, random_state=42)
    kmeans.fit(df_umap)
    labels = kmeans.predict(df_umap)

    with open( f'{config.DataConfig.models_path}/kmeans_model.pkl', 'wb') as file:
        pickle.dump(kmeans, file)
    return  df_umap,labels



