import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


df = pd.read_csv("data/wdbc.data", header=None)


columns = [
    "id",
    "diagnosis",
    "radius_mean",
    "texture_mean",
    "perimeter_mean",
    "area_mean",
    "smoothness_mean",
    "compactness_mean",
    "concavity_mean",
    "concave_points_mean",
    "symmetry_mean",
    "fractal_dimension_mean",
    "radius_se",
    "texture_se",
    "perimeter_se",
    "area_se",
    "smoothness_se",
    "compactness_se",
    "concavity_se",
    "concave_points_se",
    "symmetry_se",
    "fractal_dimension_se",
    "radius_worst",
    "texture_worst",
    "perimeter_worst",
    "area_worst",
    "smoothness_worst",
    "compactness_worst",
    "concavity_worst",
    "concave_points_worst",
    "symmetry_worst",
    "fractal_dimension_worst",
]

df.columns = columns

X = df.drop(columns=["id", "diagnosis"])  # 30 numeric features
y = df["diagnosis"]  # target column
y = y.map({"B": 0, "M": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardizing the features
pipeline = Pipeline([("scaler", StandardScaler())])
pipeline.fit(X_train)
X_train_scaled = pipeline.transform(X_train)
X_test_scaled = pipeline.transform(X_test)
scaler = pipeline.named_steps["scaler"]

# Plotting the distribution of diagnosis
diagnosis_counts = df["diagnosis"].value_counts().reindex(["B", "M"])
plt.figure(figsize=(10, 7))

plt.bar(["Benign (B)", "Malignant (M)"], diagnosis_counts.values)
plt.title("Breast Cancer Diagnosis Distribution")
plt.xlabel("Diagnosis")
plt.ylabel("Number of Samples")

for index, value in enumerate(diagnosis_counts.values):
    plt.text(index, value + 5, str(value), ha="center")
plt.tight_layout()
plt.savefig("media/diagnosis_distribution.png", dpi=300, bbox_inches="tight")
plt.show()


if __name__ == "__main__":
    pass
