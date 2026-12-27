# Import required packages
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Step 1: Load and examine the dataset
penguins_df = pd.read_csv(
    "https://cdn.finca.ir/project/22/penguins.csv"
)

print(penguins_df.head())
print(penguins_df.info())

# Step 2: Convert categorical variables into dummy variables
penguins_df = pd.get_dummies(penguins_df, dtype="int")

# Step 3: Standardize the data
scaler = StandardScaler()
X = scaler.fit_transform(penguins_df)

penguins_preprocessed = pd.DataFrame(
    data=X,
    columns=penguins_df.columns,
)

print(penguins_preprocessed.head(10))

# Step 4: Find a suitable number of clusters using the Elbow Method
inertia = []

for k in range(1, 10):
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10,
    ).fit(penguins_preprocessed)

    inertia.append(kmeans.inertia_)

plt.plot(range(1, 10), inertia, marker="o")
plt.xlabel("Number of clusters")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.show()

# Set the selected number of clusters
n_clusters = 4

# Step 5: Apply K-Means clustering
kmeans = KMeans(
    n_clusters=n_clusters,
    random_state=42,
    n_init=10,
).fit(penguins_preprocessed)

penguins_df["label"] = kmeans.labels_

# Visualize the clusters using culmen length
plt.scatter(
    penguins_df["label"],
    penguins_df["culmen_length_mm"],
    c=kmeans.labels_,
    cmap="viridis",
)

plt.xlabel("Cluster")
plt.ylabel("culmen_length_mm")
plt.xticks(
    range(
        int(penguins_df["label"].min()),
        int(penguins_df["label"].max()) + 1,
    )
)
plt.title(f"K-means Clustering (K={n_clusters})")
plt.show()

# Step 6: Create the final summary DataFrame
numeric_columns = [
    "culmen_length_mm",
    "culmen_depth_mm",
    "flipper_length_mm",
    "label",
]

stat_penguins = penguins_df[numeric_columns].groupby("label").mean()

print(stat_penguins)
