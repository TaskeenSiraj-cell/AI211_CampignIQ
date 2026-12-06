import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_preprocess_data(filepath="data/bank-additional-full.csv"):
    """
    Loads the UCI Bank Marketing dataset, removes leakage features,
    encodes categorical columns, and returns stratified, scaled splits.
    """
    if not os.path.exists(filepath):
        # Fallback if bank-full.csv was placed instead
        alt_path = "data/bank-full.csv"
        if os.path.exists(alt_path):
            filepath = alt_path
        else:
            raise FileNotFoundError(
                "Dataset not found! Place 'bank-additional-full.csv' or 'bank-full.csv' inside the 'data/' folder."
            )

    # UCI Bank Marketing CSV files use ';' as delimiter
    df = pd.read_csv(filepath, sep=";")
    print(f"Loaded dataset from '{filepath}' with shape: {df.shape}")

    # 1. Remove 'duration' to prevent data leakage (unknown before a call is made)
    if "duration" in df.columns:
        df = df.drop(columns=["duration"])
        print("Dropped 'duration' column to prevent data leakage.")

    # 2. Separate features (X) and binary target (y: yes=1, no=0)
    X = df.drop(columns=["y"])
    y = df["y"].map({"yes": 1, "no": 0})

    print("\nTarget class distribution:")
    print(y.value_counts(normalize=True).round(4) * 100)

    # 3. One-hot encode categorical variables
    X_encoded = pd.get_dummies(X, drop_first=True)
    feature_names = X_encoded.columns.tolist()

    # 4. Stratified train-test split (80% train, 20% test) before scaling
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.20, random_state=42, stratify=y
    )

    # 5. Fit StandardScaler ONLY on training data to avoid data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"\nPreprocessing complete -> Train shape: {X_train_scaled.shape}, Test shape: {X_test_scaled.shape}")
    return X_train_scaled, X_test_scaled, y_train, y_test, feature_names, scaler


if __name__ == "__main__":
    load_and_preprocess_data()