import pandas as pd
import requests
from io import BytesIO

API_URL = "http://localhost:8000/index/add"
CSV_PATH = "products.csv"

df = pd.read_csv(CSV_PATH)

for _, row in df.iterrows():
    product_id = int(row["product_id"])
    img_url = row["image_url"]

    try:
        img_res = requests.get(img_url, timeout=10)
        img_res.raise_for_status()

        files = {
            "file": ("image.jpg", BytesIO(img_res.content), "image/jpeg")
        }

        data = {"product_id": product_id}

        r = requests.post(API_URL, files=files, data=data, timeout=60)
        print(f"✅ {product_id}", r.json())

    except Exception as e:
        print(f"❌ {product_id}", e)
