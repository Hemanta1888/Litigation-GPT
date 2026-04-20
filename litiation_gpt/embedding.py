from sentence_transformers import SentenceTransformer
from transformers import logging
from CONFIG import EMBEDDING_MODEL


logging.set_verbosity_error()


MODEL = SentenceTransformer(EMBEDDING_MODEL)

class EmbeddingGenerator:
    """Class to generate embeddings for document chunks using SentenceTransformer."""

    def get_embedding(self, chunks):
        """Get the embedding for a given text using the SentenceTransformer model."""

        texts = [chunk["text"] for chunk in chunks]
        embedding = MODEL.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True
        )

        return embedding
