from src import configuration as config
from src import setup_data
from src import evaluate_model
from src import visualize
from src import create_model


def main():

    # Load data as DataFrame
    df=setup_data.load_data(config.DataConfig.raw_data)

    # Clean data, remove unnecessary columns
    df_clean = setup_data.clean_data(df)
    print('Data loaded and cleaned\n')

    print('Scaling numeric and encoding categorical features')
    # Scale numeric features
    df_scaled = setup_data.numeric_scaler(df_clean)

    # Encode categoric features
    df_encoded = setup_data.categoric_encoder(df_clean)

    # Join scaled and encoded features in DataFrame
    df_concat = setup_data.join_df(df_scaled, df_encoded)
    print('Features processed and concatenated\n')

    # Reduce dimensionality with UMAP
    umap_array = create_model.dim_reduction_umap(df_concat)
    print('Dimensionality reduced with UMAP\n')

    print('Training KMeans model and assigning clusters')
    # Train KMeans model and assign clusters 
    df_umap, labels = create_model.kmeans_clustering(umap_array)
    print('Clusters assigned\n')

    print('Evaluating model')
    # Evaluate model with Silhouette Score and Calinski Harabasz Score
    evaluate_model.evaluate_model(df_umap, labels)
    
    print('\nGenerating cluster visualizations and profiles')
    # Visualize clusters in UMAP reduced data and save figure
    visualize.umap_plot(df_umap, labels)

    # Countplot distribution of categorical columns across clusters and save figures
    df_clusters = visualize.categorical_cluster_plot(df, labels)

    # Generate average numeric cluster profiles and save as CSV
    cluster_profiles = visualize.cluster_profiles(df_clusters)

    # Generate scatterplots of numeric cluster profiles and save figure
    visualize.cluster_scatterplot(cluster_profiles)
    print('Cluster visualizations and profiles completed')


if __name__ == "__main__":
    main()