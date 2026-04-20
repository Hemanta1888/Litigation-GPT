import faiss

class VectorDatabase:
    """Class to handle the vector database using FAISS for efficient similarity search."""

    def __init__(self, model):
        self.model = model

    def build_index(self, embeddings):
        """Builds a FAISS index from the given embeddings."""

        faiss.normalize_L2(embeddings)
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings) # type: ignore

        return index
    
    def store_metadata(self, chunks):
        """Stores metadata for each chunk in a list."""
        return {i: chunk for i, chunk in enumerate(chunks)}
    
    def search(self, query, index, metadata, top_k):
        """Searches for the most similar chunks based on the query embedding."""
        
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)
        distances, indices = index.search(query_embedding, top_k)

        results = []
        for i, idx in enumerate(indices[0]):
            if idx in metadata:
                chunk = metadata[idx].copy()
                chunk["score"] = float(distances[0][i])
                results.append(chunk)

        return results
    
