import pandas as pd
import os

def preprocess():
    file_path = "data/raw/bank-additional/bank-additional-full.csv"

    df = pd.read_csv(file_path, sep=";")

    print("Initial Shape:", df.shape)

    # Convert target to binary
    df["y"] = df["y"].map({"yes": 1, "no": 0})

    # Save cleaned dataset
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv("data/processed/cleaned_bank_data.csv", index=False)

    print("✅ Cleaned dataset saved at data/processed/cleaned_bank_data.csv")
    print("Final Shape:", df.shape)

if __name__ == "__main__":
    preprocess()
