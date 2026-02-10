import os
import zipfile
import requests

def download_dataset():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank-additional.zip"
    save_path = "data/raw/bank-additional.zip"

    os.makedirs("data/raw", exist_ok=True)

    print("📥 Downloading dataset from UCI...")

    response = requests.get(url)
    with open(save_path, "wb") as f:
        f.write(response.content)

    print("✅ Download completed!")

    print("📦 Extracting zip file...")
    with zipfile.ZipFile(save_path, "r") as zip_ref:
        zip_ref.extractall("data/raw")

    print("✅ Dataset extracted successfully!")
    print("📂 Files extracted inside data/raw/")

if __name__ == "__main__":
    download_dataset()
