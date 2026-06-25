from typing import Dict, List

import chromadb

from src.utils.debug_log import debug_log
from src.utils.embedding_backend import load_backend_for_retrieval


class Retriever:
    def __init__(
        self,
        persist_dir: str = "data/vectorstore",
        collection_name: str = "riyad_ir",
        embedding_model: str | None = None,
    ):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(collection_name)
        self._backend = load_backend_for_retrieval(embedding_model)
        # #region agent log
        debug_log(
            run_id="post-fix",
            hypothesis_id="H1",
            location="src/rag/retrieve.py:20",
            message="Retriever embedding backend selected",
            data={"embedding_tag": self._backend.tag()},
        )
        # #endregion

    def search(self, query: str, k: int = 6, doc_type: str | None = None) -> List[Dict]:
        emb = self._backend.embed_texts([query])[0]
        where = {"doc_type": doc_type} if doc_type else None
        res = self.collection.query(query_embeddings=[emb], n_results=k, where=where)
        out = []
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        for d, m, score in zip(docs, metas, dists):
            out.append({"text": d, "meta": m, "distance": score})
        return out
