# src/model_infer.py
import argparse
import pandas as pd
import joblib
from pathlib import Path

def run_inference(model_path, data_path, output_path):
    # Load model and scaler
    model = joblib.load(model_path)
    scaler = joblib.load(Path(model_path).with_suffix(".scaler.pkl"))
    print(f"✅ Loaded model from: {model_path}")
    
    # Load new data
    df = pd.read_csv(data_path)
    print(f"✅ Loaded input data: {df.shape[0]} rows, {df.shape[1]} columns")

    # Ensure target not included
    if "claim_status" in df.columns:
        df = df.drop(columns=["claim_status"])

    # One-hot encode categorical columns (align with training features)
    df_encoded = pd.get_dummies(df, drop_first=True)

    # Align columns with model training columns
    # Load sample training data to ensure same structure
    sample_train_path = Path(model_path).parent.parent / "data" / "processed" / "claims_cleaned_sample.csv"
    train_sample = pd.read_csv(sample_train_path)
    train_sample = train_sample.drop(columns=["claim_status"])
    train_sample = pd.get_dummies(train_sample, drop_first=True)

    df_encoded = df_encoded.reindex(columns=train_sample.columns, fill_value=0)

    # Scale numeric features
    X_scaled = scaler.transform(df_encoded)

    # Run prediction
    preds = model.predict(X_scaled)
    df["predicted_claim_status"] = preds
    df["predicted_claim_status"] = df["predicted_claim_status"].map({0: "Approved", 1: "Denied"})

    # Save output
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"✅ Predictions saved to: {output_path}")

    # Print preview
    print("\nSample Predictions:\n", df.head(5))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference on new claim data")
    parser.add_argument("--model", "-m", required=True, help="Path to trained model .pkl file")
    parser.add_argument("--data", "-d", required=True, help="Path to new input CSV file")
    parser.add_argument("--output", "-o", required=True, help="Path to save predictions CSV")
    args = parser.parse_args()

    run_inference(args.model, args.data, args.output)
