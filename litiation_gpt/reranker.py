"""Reranker module to improve search result relevance using a cross-encoder model."""

from sentence_transformers import CrossEncoder
from transformers import logging
from langfuse import observe

from CONFIG import RERANK_MODEL

logging.set_verbosity_error()

reranker_model = CrossEncoder(
    RERANK_MODEL
)


class Reranker:
    """
    Class to rerank search results
    using a cross-encoder model.
    """

    @observe(
        name="reranker",
        as_type="chain",
    )
    def rerank(
        self,
        query,
        retrieved_results,
        top_n,
    ):
        """
        Rerank search results.
        """

        if not retrieved_results:
            return []

        pairs = [
            (
                query,
                res["text"],
            )
            for res in retrieved_results
        ]

        scores = reranker_model.predict(
            pairs
        )

        score_results = list(
            zip(
                retrieved_results,
                scores,
            )
        )

        score_results.sort(
            key=lambda x: x[1],
            reverse=True,
        )

        top_results = [
            res
            for res, score
            in score_results[:top_n]
        ]

        return top_results

    @observe(
        name="context-builder",
        as_type="chain",
    )
    def build_context(
        self,
        top_chunks,
        context_length,
    ):
        """
        Build context from
        reranked chunks.
        """

        context = []
        total_words = 0
        seen_texts = set()

        for chunk in top_chunks:

            text = chunk["text"]

            if text in seen_texts:
                continue

            seen_texts.add(text)

            words = text.split()
            word_count = len(words)

            remaining = (
                context_length
                - total_words
            )

            if remaining <= 0:
                break

            if word_count > remaining:

                text = " ".join(
                    words[:remaining]
                )

                word_count = remaining

            formatted = (
                f"[Section: {chunk['section']}]\n"
                f"[Para: {chunk['para_range']}]\n"
                f"{text}"
            )

            context.append(formatted)

            total_words += word_count

        final_context = "\n\n".join(
            context
        )

        return final_context