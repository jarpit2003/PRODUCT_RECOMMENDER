import os
import json
from typing import List, Dict
from app.db.pinecone_client import USE_PINECONE, get_index
from sentence_transformers import SentenceTransformer
import numpy as np

EMBED_MODEL_NAME = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
EMBED_DIM = int(os.getenv("EMBED_DIM", 384))
MODEL = SentenceTransformer(EMBED_MODEL_NAME)

# In-memory cache for product metadata for fast lookup when using Pinecone metadata
_local_meta_cache = {}

def embed_text(text: str) -> List[float]:
    v = MODEL.encode(text, normalize_embeddings=True)
    return v.tolist()

def _pinecone_query(vec, top_k=6):
    index = get_index()
    resp = index.query(vector=vec, top_k=top_k, include_metadata=True)
    results = []
    for match in resp["matches"]:
        meta = match.get("metadata", {})
        results.append({
            "uniq_id": match["id"],
            "title": meta.get("title", ""),
            "price": float(meta.get("price")) if meta.get("price") is not None else None,
            "description": meta.get("description", ""),
            "images": meta.get("images", []),
            "metadata": meta,
            "score": match.get("score", 0.0)
        })
    return results

def _faiss_query(vec, top_k=6):
    # FAISS local fallback - assumes index stores normalized vectors and we have an id->meta dict
    from app.db.pinecone_client import get_index, id_to_meta
    idx = get_index()
    vec_np = np.array(vec, dtype="float32").reshape(1, -1)
    # convert to inner product search: if vectors normalized, IP ~ cosine
    D, I = idx.search(vec_np, top_k)
    results = []
    for score, idx_id in zip(D[0].tolist(), I[0].tolist()):
        if idx_id == -1:
            continue
        meta = id_to_meta.get(str(idx_id), {})
        results.append({
            "uniq_id": str(idx_id),
            "title": meta.get("title", ""),
            "price": meta.get("price"),
            "description": meta.get("description", ""),
            "images": meta.get("images", []),
            "metadata": meta,
            "score": float(score)
        })
    return results

def get_recommendations(query: str, top_k: int = 6):
    qvec = embed_text(query)
    if USE_PINECONE:
        return _pinecone_query(qvec, top_k)
    else:
        return _faiss_query(qvec, top_k)

# simple product lookup - if using Pinecone we'll fetch metadata by id
def get_product_by_id(prod_id: str):
    if USE_PINECONE:
        idx = get_index()
        try:
            res = idx.fetch(ids=[prod_id])
            m = res["vectors"].get(prod_id, {})
            meta = m.get("metadata", {})
            return {
                "uniq_id": prod_id,
                "title": meta.get("title", ""),
                "price": float(meta.get("price")) if meta.get("price") is not None else None,
                "description": meta.get("description", ""),
                "images": meta.get("images", []),
                "metadata": meta,
            }
        except Exception:
            return None
    else:
        from app.db.pinecone_client import id_to_meta
        return id_to_meta.get(prod_id)
