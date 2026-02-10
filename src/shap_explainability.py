import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split

def generate_shap():
    df = pd.read_csv("data/processed/cleaned_bank_data.csv")

    X = df.drop("y", axis=1)
    y = df["y"]

    pipeline = joblib.load("models/bank_marketing_model.pkl")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Transform data using pipeline preprocessor
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    X_test_transformed = preprocessor.transform(X_test)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_transformed)

    os.makedirs("reports", exist_ok=True)

    plt.figure()
    shap.summary_plot(shap_values[1], X_test_transformed, show=False)
    plt.savefig("reports/shap_summary.png", bbox_inches="tight")
    plt.close()

    print("✅ SHAP summary plot saved at reports/shap_summary.png")

if __name__ == "__main__":
    generate_shap()
