import os

class DataConfig:
    """
    Configuration class for handling file paths and data related settings
    """

    path_src = os.getcwd()
    path =  f'{path_src}/'

    # Raw data path
    raw_data = f'{path}/data/raw/Ship_Performance_Dataset.csv'

    # Processed data paths
    processed_data_path = f'{path}/data/processed/'
    processed_data = f'{path}/data/processed/Ship_Performance_Dataset.csv'

    # Saved models paths
    models_path = f'{path}/models/'
    umap_model = f'{models_path}/umap_model.pkl'
    kmeans_model = f'{models_path}/kmeans_model.pkl'

    # Figures and plot path
    figures_path = f'{path}reports/'



class ModelConfig:
    """
    Configuration class for handling model related settings.
    """
    random_state= 42