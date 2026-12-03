"""Multilingual sentence embeddings (LaBSE / bge-m3 / MiniLM) for the similarity floor and verifier."""


class Embedder:
    def __init__(self, hf, device=None, prefix=""):
        import torch
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(hf, device=device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.hf, self.prefix = hf, prefix  # prefix: e.g. "query: " for multilingual-e5
        if torch.cuda.is_available():
            self.model.half()

    def encode(self, texts):
        return self.model.encode([self.prefix + t for t in texts], normalize_embeddings=True, convert_to_numpy=True, batch_size=64,
                                 show_progress_bar=False)

    def cos(self, a, b):
        ea, eb = self.encode(a), self.encode(b)
        return [float((x * y).sum()) for x, y in zip(ea, eb)]
