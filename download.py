"""Download the transactions (CC0, simulated) into data/. No Kaggle login needed."""
import io
import zipfile

import requests

URL = "https://www.kaggle.com/api/v1/datasets/download/kartik2112/fraud-detection"

if __name__ == "__main__":
    r = requests.get(URL, timeout=600)
    r.raise_for_status()
    zipfile.ZipFile(io.BytesIO(r.content)).extractall("data")
    print("saved data/fraudTrain.csv and data/fraudTest.csv")
