# src/model_train.py
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
from pathlib import Path

def train_model(input_path, model_path, target_col):
    # Load cleaned data
    df = pd.read_csv(input_path)
    print(f"✅ Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")

    # Separate features and target
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")
    
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Handle categorical data if any
    X = pd.get_dummies(X, drop_first=True)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale numeric columns
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train_scaled, y_train)
    print("✅ Model training complete.")

    # Evaluate
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {acc:.3f}")
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    # Save model and scaler
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    joblib.dump(scaler, Path(model_path).with_suffix(".scaler.pkl"))
    print(f"\n✅ Model saved to: {model_path}")
    print(f"✅ Scaler saved to: {Path(model_path).with_suffix('.scaler.pkl')}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ML model on insurance claims data")
    parser.add_argument("--input", "-i", required=True, help="Path to cleaned data CSV")
    parser.add_argument("--model", "-m", required=True, help="Path to save model (.pkl)")
    parser.add_argument("--target", "-t", required=True, help="Target column name")
    args = parser.parse_args()

    train_model(args.input, args.model, args.target)
