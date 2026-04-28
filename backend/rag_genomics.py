import pickle
import faiss
from sentence_transformers import SentenceTransformer
from backend.config import GENOMIC_INDEX_PATH, GENOMIC_METADATA_PATH


class GenomicRAG:
    def __init__(self):
        self.index = faiss.read_index(GENOMIC_INDEX_PATH)

        with open(GENOMIC_METADATA_PATH, "rb") as f:
            self.metadata = pickle.load(f)

        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

    def search(self, query: str, top_k: int = 5):
        q_emb = self.embedder.encode([query])
        D, I = self.index.search(q_emb, top_k)

        results = []
        for idx in I[0]:
            if idx == -1:
                continue
            results.append(self.metadata[idx])

        return results