import os
from dotenv import load_dotenv
load_dotenv()

USE_PINECONE = os.getenv("USE_PINECONE", "true").lower() == "true"

if USE_PINECONE:
    import pinecone
    PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
    PINECONE_ENV = os.getenv("PINECONE_ENV")  # e.g. "us-west1-gcp"
    INDEX_NAME = os.getenv("PINECONE_INDEX", "products")

    if not PINECONE_API_KEY:
        raise RuntimeError("Set PINECONE_API_KEY in .env if USE_PINECONE=true")

    pinecone.init(api_key=PINECONE_API_KEY, environment=PINECONE_ENV)

    def get_index():
        if INDEX_NAME not in pinecone.list_indexes():
            # default dimension for all-MiniLM-L6-v2 is 384
            pinecone.create_index(INDEX_NAME, dimension=int(os.getenv("EMBED_DIM", 384)))
        return pinecone.Index(INDEX_NAME)

else:
    # local fallback (FAISS) minimal wrapper
    import os
    import numpy as np
    import pickle
    from sentence_transformers import SentenceTransformer
    import faiss

    INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "data/faiss_index.pkl")
    DIM = int(os.getenv("EMBED_DIM", 384))
    index = None
    id_to_meta = {}

    def load_faiss():
        global index, id_to_meta
        if os.path.exists(INDEX_PATH):
            with open(INDEX_PATH, "rb") as f:
                obj = pickle.load(f)
                index = obj["index"]
                id_to_meta = obj["meta"]
        else:
            index = faiss.IndexFlatIP(DIM)
            id_to_meta = {}

    def get_index():
        global index
        if index is None:
            load_faiss()
        return index

    def save_faiss(idx, meta):
        import pickle
        with open(INDEX_PATH, "wb") as f:
            pickle.dump({"index": idx, "meta": meta}, f)
