"""
Usage:
    python -m app.scripts.ingest_data --csv ../../data/raw_dataset.csv

This script:
 - reads a CSV
 - builds a text field per row
 - encodes using the sentence-transformers model (same used in recommender)
 - upserts to Pinecone (or saves FAISS locally if USE_PINECONE=false)

Ensure your .env has PINECONE_API_KEY & PINECONE_ENV (if using Pinecone).
"""

import os
import argparse
import pandas as pd
from sentence_transformers import SentenceTransformer
from app.db.pinecone_client import USE_PINECONE, get_index, save_faiss
import numpy as np

EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
DIM = int(os.getenv("EMBED_DIM", 384))
MODEL = SentenceTransformer(EMBED_MODEL)

def build_text(row):
    # customize fields depending on your CSV
    parts = []
    for col in ["title", "description", "category"]:
        if col in row and pd.notna(row[col]):
            parts.append(str(row[col]))
    return " ".join(parts)

def ingest(csv_path):
    df = pd.read_csv(csv_path)
    index = get_index()

    if USE_PINECONE:
        batch = []
        for _, row in df.iterrows():
            uid = str(row.get("uniq_id", "")) or str(_)
            text = build_text(row)
            vec = MODEL.encode(text, normalize_embeddings=True).tolist()
            meta = {
                "title": row.get("title", ""),
                "description": row.get("description", ""),
                "price": row.get("price", None),
                "images": str(row.get("images", "")).split(",") if row.get("images") else [],
                "category": row.get("category", "")
            }
            batch.append((uid, vec, meta))
            if len(batch) >= 100:
                index.upsert(batch)
                batch = []
        if batch:
            index.upsert(batch)
        print("Ingested into Pinecone.")
    else:
        # FAISS local: create IndexFlatIP and add vectors
        import faiss
        vectors = []
        metas = {}
        for i, (_, row) in enumerate(df.iterrows()):
            uid = str(row.get("uniq_id", "")) or str(i)
            text = build_text(row)
            vec = MODEL.encode(text, normalize_embeddings=True).astype("float32")
            vectors.append(vec)
            metas[str(i)] = {
                "title": row.get("title", ""),
                "description": row.get("description", ""),
                "price": row.get("price", None),
                "images": str(row.get("images", "")).split(",") if row.get("images") else [],
                "category": row.get("category", "")
            }
        if vectors:
            arr = np.vstack(vectors)
            idx = faiss.IndexFlatIP(DIM)
            idx.add(arr)
            save_faiss(idx, metas)
            print("Saved FAISS local index to disk.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="path to CSV")
    args = parser.parse_args()
    ingest(args.csv)
