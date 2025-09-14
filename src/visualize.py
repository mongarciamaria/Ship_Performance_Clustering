from src import configuration as config
import seaborn as sns
import matplotlib.pyplot as plt

def umap_plot(df_umap, labels):
    """
    Plot UMAP reduced data colored by cluster labels and save visualization
    Parameters: 
    - df_umap (pd.DataFrame): DataFrame with UMAP dimensions
    - labels (numpy.ndarray): Cluster labels

    Returns:
    - None
    """

    xs = df_umap.iloc[:,0]
    ys = df_umap.iloc[:,1]
    sns.scatterplot(x=xs,y=ys, hue=labels, palette='viridis')

    plt.title("Cluster Visualization using UMAP")
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.legend(title='Cluster')
    
    plt.savefig(f'{config.DataConfig.figures_path}/umap_plot.png')



def categorical_cluster_plot(df, labels):
    """
    Countplot distriburtion of categorical columns across clusters and save figures
    
    Parameters:
    - df_clusters (pd.DataFrame): Dataset with data and cluster columns
    - labels (numpy.ndarray): Cluster labels

    Returns:
    - None
    """
    
    df_clusters = df.copy()
    df_clusters['cluster'] = labels
    
    plt.figure()
    for col in ['Route_Type', 'Ship_Type']:
        
        sns.countplot(data=df_clusters,x='cluster', palette='viridis',hue=col,legend=True)
        plt.title(f'{col.replace('_',(' '))} per cluster')
        plt.legend(title=col, bbox_to_anchor=(1, 1))
        plt.savefig(f'{config.DataConfig.figures_path}/{col}_clusters_countplot.png')
    return df_clusters


def cluster_profiles(df_clusters):
    """
    Generate average numeric cluster profiles and save as CSV 

    Parameters:
    - df_clusters (pd.DataFrame): Dataset with data and cluster columns
    
    Returns:
    - None
    """
    cluster_profiles = df_clusters.select_dtypes(include=['int','float']).groupby('cluster').mean()
    cluster_profiles_t = cluster_profiles.T
    
    cluster_profiles_t.to_csv(f'{config.DataConfig.figures_path}/profiles.csv')

    return cluster_profiles



def cluster_scatterplot(cluster_profiles):
    """
    Generate scatterplots of numeric cluster profiles and save figure

    Parameters:
    - cluster_profiles (pd.DataFrame): Cluster profile dataframe

    Returns:
    - None
    """
    plt.figure(figsize=(14,8))
    plt.tight_layout()
    plt.subplots_adjust(wspace=0.2, hspace=0.4)

    plt.subplot(2,2,1)
    sns.scatterplot(x=cluster_profiles['Efficiency_nm_per_kWh'], y=cluster_profiles['Speed_Over_Ground_knots'],hue=cluster_profiles.index, palette='viridis' , s=100)
    plt.title("Efficency per kWh vs Speed Over Ground knots")

    plt.subplot(2,2,2)
    sns.scatterplot(x=cluster_profiles['Revenue_per_Voyage_USD'], y=cluster_profiles['Operational_Cost_USD'],hue=cluster_profiles.index, palette='viridis' , s=100)
    plt.title("Revenue per Voyage USD vs Operational Cost USD")

    plt.subplot(2,2,3)
    sns.scatterplot(x=cluster_profiles['Distance_Traveled_nm'], y=cluster_profiles['Cargo_Weight_tons'],hue=cluster_profiles.index, palette='viridis' , s=100)
    plt.title("Distance Traveled vs Cargo Weight tons")

    plt.subplot(2,2,4)
    sns.scatterplot(x=cluster_profiles['Engine_Power_kW'], y=cluster_profiles['Speed_Over_Ground_knots'],hue=cluster_profiles.index, palette='viridis' , s=100)
    plt.title("Engine Power kW vs Speed Over Ground knots")

    plt.suptitle("Cluster Profiles")
    plt.savefig(f'{config.DataConfig.figures_path}/cluster_scatterplot.png')

