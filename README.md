# Ship performance analysis through clustering

This project aims to analyze ship performance metrics to discover trends and deliver insights geared toward operational optimization. 
Unsupervised learning algorithms such as KMeans clustering and UMAP are used to identify behavior patterns across various vessels.

## Data

Synthetic dataset containing metrics and attributes of various ship types in the Gulf of Guinea. 

### Features

- **Date**: Timestamp of the data entry
- **Ship Type**: Type of vessel
- **Route Type**: Type of route
- **Engine Type**: Type of ship engine
- **Maintenance Status**: Maintenance condition
- **Weather Condition**: Prevailing weather conditions
- **Speed Over Ground knots**: Average speed of the ship in knots
- **Engine Power kW**: Engine power in kilowatts
- **Distance Traveled nm**: Total distance traveled in nautical miles
- **Operational Cost USD**: Operational cost per voyage in USD
- **Revenue per Voyage USD**: Revenue generated per voyage in USD
- **Efficiency nm per kWh**: Energy efficiency calculated in nautical miles per kilowatt-hour
- **Draft meters**: Draft of the vessel in meters
- **Cargo Weight in tons**: Weight of cargo in tons
- **Seasonal Impact Score**: Score indicating seasonal impact
- **Weekly Voyage Count**: Number of voyages completed weekly
- **Average Load Percentage**: Average load capacity utilized
- **Turnaround Time hours**: Time taken for turnaround operations in hours


### Data source
 Ship Performance Clustering Dataset (Kaggle)

Link: https://www.kaggle.com/datasets/jeleeladekunlefijabi/ship-performance-clustering-dataset?utm_source=chatgpt.com


## Requirements

To install the required packages, run:
```
pip install -r requirements.txt
```

## Usage

### Run the main script
```
python -m src.main
```
This will:

- Load and preprocess the dataset
- Scale numerical and encode categorical features
- Apply UMAP dimensionality reduction and save model
- Perform KMeans clustering and save model
- Evaluate the model with Silhouette and Calinski-Harabasz scores
- Generate and save cluster visualizations


## Results

- **Clustering models:** Trained UMAP and KMeans models stored in /models.
- **Visualizations:** UMAP scatterplots, categorical distributions and cluster profile plots saved in /reports. 
- **Cluster insights:**  Profiles with average performance metrics saved as CSV in /reports.

##  Insights

The clustering resulted in four distinct vessel performance profiles:

### Cluster 0 - Balanced performers

Consists of Container Ships and Bulk Carriers operating in long-haul or coastal routes. With balanced costs, revenues and efficiency, demonstrates balanced vessels good for maintaining consistent operations but average in performance.


### Cluster 1 - Inefficient high speed vessels

Composed of Fish Carrier and Tanker in short-haul and transoceanic routes, it shows the weakest performance profile. 
It contains high speed vessels with powerful engines that generate the highest operational costs and lowest revenue per voyage.


### Cluster 2 - Best performers

Including Container Ships and Bulk Carriers in short-haul and transoceanic routes, emerges as the best performing cluster. They combine the best speed and efficiency with strong revenues and competitive costs.

### Cluster 3 - Profitable through volume

Containing Fish Carrier and Tankers in long-haul or coastal routes, this group has the vessels with heaviest cargo weight, maximizing transported volume while keeping operational costs low and high revenue for voyage achieving high profitability despite having lower speed.



## License

This project is licensed under the MIT License. See the LICENSE file for more details.

