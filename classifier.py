"""
Iris Flower Classification using K-Nearest Neighbors (KNN)
Author: [Your Name]
Description:
    A supervised machine learning project that classifies iris flowers
    into three species (Setosa, Versicolor, Virginica) based on
    sepal and petal measurements.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    f1_score,
)

OUTPUT_DIR = "outputs"

# Agar outputs folder exist nahi karta, to khud bana lo (koi error nahi ayegi)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data():
    """Load the Iris dataset and return features (X) and labels (y)."""
    iris = load_iris()
    return iris.data, iris.target, iris.target_names, iris.feature_names


def explore_data(X, y, feature_names, target_names):
    """Print a basic summary of the dataset."""
    df = pd.DataFrame(X, columns=feature_names)
    df["species"] = pd.Categorical.from_codes(y, target_names)

    print("Dataset shape:", X.shape)
    print("Classes:", list(target_names))
    print("\nClass distribution:\n", df["species"].value_counts())
    return df


def preprocess_data(X, y, test_size=0.2, random_state=42):
    """Split into train/test sets and apply feature scaling."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test


def find_best_k(X_train, X_test, y_train, y_test, k_range=range(1, 21)):
    """Find the optimal K value using the elbow method and save the plot."""
    error_rates = []
    for k in k_range:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        error_rates.append(np.mean(preds != y_test))

    plt.figure(figsize=(8, 5))
    plt.plot(list(k_range), error_rates, marker="o", linestyle="--")
    plt.title("Error Rate vs K Value")
    plt.xlabel("K")
    plt.ylabel("Error Rate")
    plt.grid(True)
    plt.savefig(f"{OUTPUT_DIR}/elbow_curve.png", dpi=100, bbox_inches="tight")
    plt.close()

    best_k = list(k_range)[error_rates.index(min(error_rates))]
    return best_k


def train_model(X_train, y_train, k):
    """Train a KNN classifier."""
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test, target_names):
    """Evaluate the trained model and save a confusion matrix plot."""
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="weighted")
    cm = confusion_matrix(y_test, predictions)

    print(f"\nAccuracy: {accuracy * 100:.2f}%")
    print(f"F1 Score: {f1:.4f}")
    print("\nClassification Report:\n", classification_report(
        y_test, predictions, target_names=target_names
    ))

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=target_names, yticklabels=target_names
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png", dpi=100, bbox_inches="tight")
    plt.close()

    return accuracy, f1, cm


def main():
    X, y, target_names, feature_names = load_data()
    explore_data(X, y, feature_names, target_names)

    X_train, X_test, y_train, y_test = preprocess_data(X, y)

    best_k = find_best_k(X_train, X_test, y_train, y_test)
    print(f"\nBest K found: {best_k}")

    model = train_model(X_train, y_train, best_k)
    evaluate_model(model, X_test, y_test, target_names)


if __name__ == "__main__":
    main()
