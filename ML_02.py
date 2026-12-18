import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
data=pd.read_csv("Mall_Customers.csv")
print("Dataset loaded successfully!")
print("Number of customers:",len(data))
print("Columns:",list(data.columns))
features=["Annual Income (k$)","Spending Score (1-100)"]
X=data[features]
scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)
inertia=[]
silhouette_scores=[]
k_values=range(2,11)
for k in k_values:
    temp_model=KMeans(n_clusters=k,random_state=42,n_init=10)
    labels=temp_model.fit_predict(X_scaled)
    inertia.append(temp_model.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled,labels))
best_k=list(k_values)[silhouette_scores.index(max(silhouette_scores))]
print("\nOptimal number of clusters:",best_k)
print("Best silhouette score:",round(max(silhouette_scores),4))
plt.figure(figsize=(8,5))
plt.plot(list(k_values),inertia,marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.xticks(list(k_values))
plt.grid(True)
plt.savefig("Elbow_Method.png")
plt.show()
plt.figure(figsize=(8,5))
plt.plot(list(k_values),silhouette_scores,marker="o")
plt.title("Silhouette Scores")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")
plt.xticks(list(k_values))
plt.grid(True)
plt.savefig("Silhouette_Scores.png")
plt.show()
model=KMeans(n_clusters=best_k,random_state=42,n_init=10)
data["Cluster"]=model.fit_predict(X_scaled)
centers=scaler.inverse_transform(model.cluster_centers_)
print("\nCustomer segmentation completed!")
print("\nNumber of customers in each cluster:")
print(data["Cluster"].value_counts().sort_index())
print("\nCustomer segment profiles:")
profile=data.groupby("Cluster").agg(Customer_Count=("CustomerID","count"),Average_Age=("Age","mean"),Average_Income=("Annual Income (k$)","mean"),Average_Spending_Score=("Spending Score (1-100)","mean"))
print(profile.round(2))
plt.figure(figsize=(10,7))
for cluster in sorted(data["Cluster"].unique()):
    cluster_data=data[data["Cluster"]==cluster]
    plt.scatter(cluster_data["Annual Income (k$)"],cluster_data["Spending Score (1-100)"],label="Cluster "+str(cluster),s=60)
plt.scatter(centers[:,0],centers[:,1],marker="X",s=250,c="black",label="Centroids")
plt.title("Customer Segmentation using K-Means")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.grid(True)
plt.savefig("Customer_Segments.png")
plt.show()
data.to_csv("Customer_Segments.csv",index=False)
print("\nCluster interpretation:")
for cluster in sorted(data["Cluster"].unique()):
    income=profile.loc[cluster,"Average_Income"]
    spending=profile.loc[cluster,"Average_Spending_Score"]
    if income>=data["Annual Income (k$)"].median() and spending>=data["Spending Score (1-100)"].median():
        description="High income, high spending customers"
    elif income>=data["Annual Income (k$)"].median() and spending<data["Spending Score (1-100)"].median():
        description="High income, low spending customers"
    elif income<data["Annual Income (k$)"].median() and spending>=data["Spending Score (1-100)"].median():
        description="Low income, high spending customers"
    else:
        description="Low income, low spending customers"
    print("Cluster",cluster,":",description)
print("\nPredict the segment of a new customer:")
income=float(input("Enter annual income in thousands: "))
spending=float(input("Enter spending score (1-100): "))
new_customer=scaler.transform([[income,spending]])
predicted_cluster=model.predict(new_customer)[0]
print("Customer belongs to Cluster",predicted_cluster)
print("Average profile of this cluster:")
print(profile.loc[predicted_cluster].round(2))
print("\nFiles saved: Customer_Segments.csv, Elbow_Method.png, Silhouette_Scores.png, Customer_Segments.png")
