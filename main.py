from fastapi import FastAPI, UploadFile, Form
from typing import List
from PIL import Image
import torch
import open_clip
import torch.nn.functional as F
import numpy as np
import faiss
import os
import threading

# ======================
# APP
# ======================
app = FastAPI()

device = "cpu"

# ======================
# LOAD CLIP
# ======================
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="openai"
)
model.to(device).eval()
torch.set_grad_enabled(False)

# ======================
# FAISS CONFIG
# ======================
DIM = model.visual.output_dim
SCORE_THRESHOLD = 0.6
INDEX_PATH = "products.index"

index_lock = threading.Lock()


def create_index():
    base = faiss.IndexFlatIP(DIM)
    return faiss.IndexIDMap2(base)


if os.path.exists(INDEX_PATH):
    index = faiss.read_index(INDEX_PATH)
    print("✅ FAISS Index loaded")
else:
    index = create_index()
    print("⚠️ FAISS Index created")

# ======================
# HEALTH
# ======================


@app.get("/")
def health():
    return {
        "status": "ok",
        "total_vectors": index.ntotal
    }

# =====================================================
# API 1: ADD SINGLE IMAGE
# =====================================================


@app.post("/index/add")
async def add_image(
    file: UploadFile,
    product_id: int = Form(...)
):
    file.file.seek(0)
    image = Image.open(file.file).convert("RGB")

    x = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        emb = model.encode_image(x)
        emb = F.normalize(emb, dim=-1)

    vector = emb.cpu().numpy().astype("float32")
    ids = np.array([product_id], dtype="int64")

    with index_lock:
        index.add_with_ids(vector, ids)
        faiss.write_index(index, INDEX_PATH)

    return {
        "product_id": product_id,
        "total_vectors": index.ntotal
    }

# =====================================================
# API 2: ADD BATCH IMAGES WITH PRODUCT ID
# =====================================================


@app.post("/index/add-batch")
async def add_images_batch(
    files: List[UploadFile],
    product_ids: List[int] = Form(...)
):
    if len(files) != len(product_ids):
        return {"error": "files và product_ids phải cùng số lượng"}

    BATCH_SIZE = 2  # an toàn cho ViT-B-32 CPU
    vectors = []
    ids = []

    for i in range(0, len(files), BATCH_SIZE):
        batch_files = files[i:i + BATCH_SIZE]
        batch_ids = product_ids[i:i + BATCH_SIZE]

        imgs = []
        valid_ids = []

        for f, pid in zip(batch_files, batch_ids):
            try:
                f.file.seek(0)
                imgs.append(Image.open(f.file).convert("RGB"))
                valid_ids.append(pid)
            except Exception:
                continue

        if not imgs:
            continue

        x = torch.stack([
            preprocess(img) for img in imgs
        ]).to(device)

        with torch.no_grad():
            emb = model.encode_image(x)
            emb = F.normalize(emb, dim=-1)

        vectors.append(emb.cpu().numpy())
        ids.extend(valid_ids)

        # 🔥 giải phóng sớm
        del imgs, x, emb

    if not vectors:
        return {"error": "Không có ảnh hợp lệ"}

    vectors = np.vstack(vectors).astype("float32")
    ids = np.array(ids, dtype="int64")

    with index_lock:
        index.add_with_ids(vectors, ids)
        faiss.write_index(index, INDEX_PATH)

    return {
        "added_images": len(vectors),
        "unique_products": len(set(ids.tolist())),
        "total_vectors": index.ntotal
    }


# =====================================================
# API 3: SEARCH IMAGE
# =====================================================


@app.post("/search/image")
async def search_image(
    file: UploadFile,
    top_k: int = 10
):
    if index.ntotal == 0:
        return {"total_vectors": 0, "results": []}

    file.file.seek(0)
    image = Image.open(file.file).convert("RGB")
    x = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        emb = model.encode_image(x)
        emb = F.normalize(emb, dim=-1)

    query = emb.cpu().numpy().astype("float32")

    SEARCH_K = max(top_k * 3, 10)
    k = min(SEARCH_K, index.ntotal)

    scores, ids = index.search(query, k)

    results = []
    seen = set()

    for pid, score in zip(ids[0], scores[0]):
        if pid < 0 or score < SCORE_THRESHOLD:
            continue
        if pid in seen:
            continue

        seen.add(pid)
        results.append({
            "product_id": int(pid),
            "score": float(score)
        })

        if len(results) >= top_k:
            break

    return {
        "total_vectors": index.ntotal,
        "threshold": SCORE_THRESHOLD,
        "results": results
    }
