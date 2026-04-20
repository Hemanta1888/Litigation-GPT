"""Reranker module to improve search result relevance using a cross-encoder model."""
from sentence_transformers import CrossEncoder
from transformers import logging
from CONFIG import RERANK_MODEL

logging.set_verbosity_error()

reranker_model = CrossEncoder(RERANK_MODEL)

class Reranker:
    """Class to rerank search results using a cross-encoder model."""


    def rerank(self, query, retrieved_results, top_n):
        """Rerank the search results based on relevance to the query."""

        pairs = [(query, res["text"]) for res in retrieved_results]
        scores = reranker_model.predict(pairs)
        score_results = list(zip(retrieved_results, scores))
        score_results.sort(key=lambda x: x[1], reverse=True)

        top_results = [res for res, score in score_results[:top_n]]

        return top_results
    
    def build_context(self, top_chunks, context_length):
        """Build a context string from the top reranked results."""
        context = []
        total_tokens = 0
        seen_texts = set()

        for chunk in top_chunks:
            text = chunk["text"]
            tokens = len(text.split())

            if text in seen_texts:
                continue
            seen_texts.add(text)

            if total_tokens + tokens > context_length:
                break

            formatted = f"""
[Section: {chunk['section']}]
[Para: {chunk['para_range']}]
{text}
"""
            context.append(formatted)
            total_tokens += tokens
        
        return "\n\n".join(context)