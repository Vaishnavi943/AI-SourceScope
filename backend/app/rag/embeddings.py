"""One interface, two backends (chosen by EMBEDDING_PROVIDER in .env).

All vectors are L2-normalised, so cosine similarity == dot product. That makes the
0-1 score conversion in Phase 3 simple.
"""
from functools import lru_cache

from app.config import settings

# bge models work best when *queries* (not documents) carry this instruction.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self):
        self.provider = settings.embedding_provider
        if self.provider == "openai":
            from openai import OpenAI
            self._client = OpenAI(api_key=settings.openai_api_key)
            self._model_name = settings.openai_embedding_model
        elif self.provider == "local":
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(settings.embedding_model)
            self._model_name = settings.embedding_model
        else:
            raise ValueError("EMBEDDING_PROVIDER must be 'local' or 'openai'")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.provider == "openai":
            out = []
            for i in range(0, len(texts), 100):  # API accepts batches; keep them modest
                resp = self._client.embeddings.create(model=self._model_name, input=texts[i:i + 100])
                out.extend(d.embedding for d in resp.data)
            return out
        return self._model.encode(texts, batch_size=32, normalize_embeddings=True,
                                  show_progress_bar=False).tolist()

    def embed_query(self, text: str) -> list[float]:
        if self.provider == "local" and "bge" in self._model_name.lower():
            text = BGE_QUERY_PREFIX + text
        return self.embed_documents([text])[0]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Load the model once per process (loading is the slow part)."""
    return Embedder()
