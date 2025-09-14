import pandas as pd
from src import configuration as config
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

def load_data (path):
    """
    Load data from a CSV file into a Pandas DataFrame.
    
    Parameters:
    - path (str): Path to the CSV file.

    Returns:
    - df (pd.DataFrame): Raw dataset
    """
    df = pd.read_csv(path).copy()
    return df



def clean_data(df):
    """
    Drop unnecesary columns and remove missing values

    Parameters:
    - df (pd.DataFrame): Raw dataset

    Returns: 
    - df (pd.DataFrame): Cleaned dataset
    """
    df.drop(columns=['Date'], inplace=True)
    df.dropna(inplace=True)
    return df


def numeric_scaler(df):
    """
    Scale numeric features with MinMaxScaler and save processed data

    Parameters:
    - df (pd.DataFrame): Dataframe with numeric columns

    Returns:
    - df_scaled (pd.DataFrame): Dataframe with scaled numeric columns 
    """
    df_numeric = df.select_dtypes(include=['float', 'int']).columns
    scaler = MinMaxScaler()
    df_scaled = scaler.fit_transform(df[df_numeric])
    df_scaled = pd.DataFrame(df_scaled, columns=df_numeric)
    df_scaled.to_csv(config.DataConfig.processed_data_path + 'numeric_df_scaled.csv', index=False)
    return df_scaled



def categoric_encoder(df):
    """
    Encode categoric features with LabelEncoder

    Parameters:
    - df (pd.DataFrame): Dataframe with categoric columns

    Returns:
    df_encoded (pd.DataFrame): Dataframe with encoded categoric columns
    """
    categoric_variables = df.select_dtypes(include='object').columns
    df_encoded = pd.DataFrame()
    for col in categoric_variables:
        encoder = LabelEncoder()
        col_encoded = pd.DataFrame(encoder.fit_transform(df[col]), columns=[col])
        df_encoded = pd.concat([df_encoded, col_encoded], axis=1)
    df_encoded.to_csv(config.DataConfig.processed_data_path + 'categoric_df_encoded.csv', index=False)
    return df_encoded

def join_df(numeric_df, categoric_df):
    """
    Join numeric and categoric dataframes 

    Parameters:
    - numeric_df: Dataframe with scaled numeric features 
    - categoric_df: Dataframe with encoded categoric features

    Returns:
    - df_concat (pd.Dataframe): Dataframe with numeric and categoric features
    """    
    df_concat = pd.concat([numeric_df, categoric_df], axis=1)  
    return df_concat



