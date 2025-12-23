from fastapi import FastAPI, UploadFile, Form
from PIL import Image
import torch
import open_clip
import torch.nn.functional as F
import numpy as np
import faiss
import os

# ======================
# APP
# ======================
app = FastAPI()

device = "cuda" if torch.cuda.is_available() else "cpu"

# ======================
# LOAD CLIP
# ======================
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-L-14",
    pretrained="openai"
)
model.to(device).eval()

# ======================
# FAISS CONFIG
# ======================
DIM = model.visual.output_dim
SCORE_THRESHOLD = 0.8
INDEX_PATH = "products.index"


def create_index():
    base = faiss.IndexFlatIP(DIM)
    return faiss.IndexIDMap2(base)


if os.path.exists(INDEX_PATH):
    index = faiss.read_index(INDEX_PATH)
    print("✅ FAISS IndexIDMap loaded")
else:
    index = create_index()
    print("⚠️ FAISS IndexIDMap created")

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
# API 1: ADD IMAGE → VECTOR → FAISS (WITH ID)
# =====================================================


@app.post("/index/add")
async def add_image(
    file: UploadFile,
    product_id: int = Form(...)
):
    image = Image.open(file.file).convert("RGB")
    x = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        emb = model.encode_image(x)
        emb = F.normalize(emb, dim=-1)

    vector = emb.cpu().numpy().astype("float32")  # (1, 512)

    ids = np.array([product_id], dtype="int64")
    index.add_with_ids(vector, ids)

    faiss.write_index(index, INDEX_PATH)

    return {
        "product_id": product_id,
        "vector_dim": vector.shape[1],
        "total_vectors": index.ntotal
    }

# =====================================================
# API 2: SEARCH IMAGE SIMILARITY
# =====================================================


@app.post("/search/image")
async def search_image(
    file: UploadFile,
    top_k: int = 3
):
    # 1. Guard
    if index.ntotal == 0:
        return {"total_vectors": 0, "results": []}

    # 2. Load image
    file.file.seek(0)
    image = Image.open(file.file).convert("RGB")
    x = preprocess(image).unsqueeze(0).to(device)

    # 3. Encode
    with torch.no_grad():
        emb = model.encode_image(x)
        emb = F.normalize(emb, dim=-1)

    query = emb.cpu().numpy().astype("float32")

    # 4. FAISS search (search rộng hơn)
    SEARCH_K = max(top_k * 3, 10)  # ví dụ: top_k=3 → search 10
    k = min(SEARCH_K, index.ntotal)

    scores, ids = index.search(query, k)

    # 5. Filter theo threshold
    results = []
    for pid, score in zip(ids[0], scores[0]):
        if pid < 0:
            continue
        if score < SCORE_THRESHOLD:
            continue

        results.append({
            "product_id": int(pid),
            "score": float(score)
        })

        if len(results) >= top_k:
            break

    # 6. Return
    return {
        "total_vectors": index.ntotal,
        "threshold": SCORE_THRESHOLD,
        "results": results
    }
