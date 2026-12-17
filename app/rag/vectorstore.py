from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from app.config import settings

# A new collection name starts clean: the old default collection ("langchain") is left behind, untouched.
COLLECTION_NAME = "rfp_docs"

_embeddings = None
_vectorstore = None

def get_embeddings():
    global _embeddings
    if _embeddings is None:
        # Runs entirely locally on CPU, $0 embedding costs
        _embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
    return _embeddings

def get_vectorstore() -> Chroma:
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=settings.CHROMA_PERSIST_DIR,
            embedding_function=get_embeddings(),
            collection_metadata={"hnsw:space": "cosine"}
        )
    return _vectorstore

def reset_vectorstore() -> Chroma:
    """Deletes every indexed chunk and returns a fresh, empty store."""
    global _vectorstore
    try:
        get_vectorstore().delete_collection()
    except Exception:
        pass
    _vectorstore = None
    return get_vectorstore()

def list_rfps() -> list[dict]:
    """Distinct RFPs currently in the index (one entry per RFP ID)."""
    data = get_vectorstore().get(include=["metadatas"])
    found = {}
    for m in data.get("metadatas") or []:
        rid = (m or {}).get("rfp_id")
        if rid and rid != "UNKNOWN" and rid not in found:
            found[rid] = {"rfp_id": rid, "client": m.get("client", "UNKNOWN"), "vendor": m.get("vendor", "UNKNOWN")}
    return sorted(found.values(), key=lambda r: r["rfp_id"])
