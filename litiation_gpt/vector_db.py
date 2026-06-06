import faiss
import pickle

from langfuse import observe


class VectorDatabase:
    """
    Class to handle the vector database using FAISS
    for efficient similarity search.
    """

    def __init__(self, model):
        self.model = model

    def build_index(self, embeddings):
        """
        Builds a FAISS index from the given embeddings.
        """

        faiss.normalize_L2(embeddings)

        dimension = embeddings.shape[1]

        index = faiss.IndexFlatIP(dimension)

        index.add(embeddings)  # type: ignore

        return index

    def store_metadata(self, chunks):
        """
        Stores metadata for each chunk.
        """

        return {
            i: chunk
            for i, chunk in enumerate(chunks)
        }

    @observe(
        name="vector-search",
        as_type="retriever",
    )
    def search(
        self,
        query,
        index,
        metadata,
        top_k,
    ):
        """
        Searches for the most similar chunks
        based on the query embedding.
        """

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        distances, indices = index.search(
            query_embedding,
            top_k,
        )

        results = []

        for i, idx in enumerate(indices[0]):

            if idx in metadata:

                chunk = metadata[idx].copy()

                chunk["score"] = float(
                    distances[0][i]
                )

                results.append(chunk)

        return results

    def save_index(
        self,
        index,
        path="vector.index",
    ):
        """
        Save FAISS index.
        """

        faiss.write_index(index, path)

    def load_index(
        self,
        path="vector.index",
    ):
        """
        Load FAISS index.
        """

        return faiss.read_index(path)

    def save_metadata(
        self,
        metadata,
        path="metadata.pkl",
    ):
        """
        Save metadata.
        """

        with open(path, "wb") as f:
            pickle.dump(metadata, f)

    def load_metadata(
        self,
        path="metadata.pkl",
    ):
        """
        Load metadata.
        """

        try:

            with open(path, "rb") as f:
                return pickle.load(f)

        except Exception as e:

            raise RuntimeError(
                f"Failed to load metadata: {e}"
            )