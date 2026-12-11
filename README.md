# Customer Segmentation using K-Means Clustering

## About this Project
This project groups mall customers into different segments based on their Annual Income and Spending Score. This helps businesses understand their customers better and create better marketing strategies.

## Dataset Used
Mall_Customers.csv - Contains 200 customers with details like Age, Annual Income, and Spending Score.

## Technologies Used
- Python
- Pandas
- Matplotlib
- Scikit-learn (K-Means)

## How to Run
1. Install required libraries:
   pip install pandas matplotlib scikit-learn
2. Run the code:
   python main.py

## Steps Followed
1. Loaded and explored the dataset
2. Used Elbow Method to find the best value of K
3. Found K = 5 as the best number of clusters
4. Applied K-Means Clustering and visualized the 5 customer groups

## Results - 5 Customer Segments Found
1. Cluster 1 - Premium Customers: High Income, High Spending
2. Cluster 3 - Careful Rich Customers: High Income, Low Spending
3. Cluster 2 - Impulsive Customers: Low Income, High Spending
4. Cluster 4 - Budget Customers: Low Income, Low Spending
5. Cluster 0 - Average Customers: Medium Income, Medium Spending

## Project Files
- main.py - Main Python code
- Mall_Customers.csv - Dataset

## Author
Rayna Sharma
