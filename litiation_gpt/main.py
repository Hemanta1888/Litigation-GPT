from embedding import MODEL
from vector_db import VectorDatabase
from reranker import Reranker
from llm_response import LLMResponse
from memory import ConversationMemory
from observability import langfuse

from CONFIG import (
    TOP_K,
    TOP_N,
    OLLAMA_MODEL,
    CONTEXT_WINDOW,
    MAX_WORDS_CONTEXT,
)

import re
import os
from time import time


def is_follow_up(query):
    follow_up_keywords = [
        "more",
        "additional",
        "further",
        "clarify",
        "expand",
        "elaborate",
        "details",
        "why",
        "how",
        "what else",
        "it",
        "that",
        "this",
        "they",
        "those",
        "above",
        "he",
        "she",
        "him",
        "her",
        "his",
        "their",
    ]

    q = query.lower()

    return any(
        word in q
        for word in follow_up_keywords
    )


def replace_pronouns(query, entity):

    pronouns = (
        r"\b("
        r"he|she|him|her|his|"
        r"they|them|their|it"
        r")\b"
    )

    return re.sub(
        pronouns,
        entity,
        query,
        flags=re.IGNORECASE,
    )


def enhance_query(
    query,
    conversation_memory,
):

    if not is_follow_up(query):
        return query

    last_entity = (
        conversation_memory.get_last_entity()
    )

    if not last_entity:
        return query

    enhanced = replace_pronouns(
        query,
        last_entity,
    )

    if enhanced == query:
        enhanced = (
            f"{query} regarding "
            f"{last_entity}"
        )

    return enhanced


def main():

    conversation_memory = (
        ConversationMemory(
            max_length=CONTEXT_WINDOW
        )
    )

    vector_db = VectorDatabase(MODEL)

    if not os.path.exists(
        "embedding_data/vector.index"
    ):
        raise FileNotFoundError(
            "vector.index not found. "
            "Run ingest.py first."
        )

    print(
        "Loading existing vector database..."
    )

    index = vector_db.load_index(
        "embedding_data/vector.index"
    )

    if not os.path.exists(
        "embedding_data/metadata.pkl"
    ):
        raise FileNotFoundError(
            "metadata.pkl not found. "
            "Run ingest.py first."
        )

    print(
        "Loading existing metadata..."
    )

    metadata = vector_db.load_metadata(
        "embedding_data/metadata.pkl"
    )

    reranker = Reranker()

    llm_response = LLMResponse(
        OLLAMA_MODEL
    )

    while True:

        query = input(
            "\nEnter your legal query "
            "(or 'exit'): "
        ).strip()

        if query.lower() in [
            "exit",
            "quit",
        ]:
            print(
                "Exiting application..."
            )

            langfuse.flush()

            break

        with (
            langfuse
            .start_as_current_observation(
                name="legal-rag-query",
                as_type="chain",
            )
            as trace
        ):

            trace.update(
                input={
                    "query": query,
                }
            )

            enhanced_query = (
                enhance_query(
                    query,
                    conversation_memory,
                )
            )

            try:

                start_time = time()

                results = (
                    vector_db.search(
                        enhanced_query,
                        index,
                        metadata,
                        TOP_K,
                    )
                )

            except Exception as e:

                trace.update(
                    output={
                        "error": str(e)
                    }
                )

                print(
                    f"Search failed: {e}"
                )

                continue

            if not results:

                trace.update(
                    output={
                        "status":
                        "no_results_found"
                    }
                )

                print(
                    "No relevant "
                    "documents found."
                )

                continue

            start_time = time()

            top_results = (
                reranker.rerank(
                    enhanced_query,
                    results,
                    TOP_N,
                )
            )

            start_time = time()

            context = (
                reranker.build_context(
                    top_results,
                    context_length=
                    MAX_WORDS_CONTEXT,
                )
            )

            if not context.strip():

                trace.update(
                    output={
                        "status":
                        "empty_context"
                    }
                )

                continue

            memory_context = (
                conversation_memory
                .get_context()
            )


            response = (
                llm_response
                .generate_response(
                    enhanced_query,
                    context,
                    memory_context,
                )
            )

            if (
                "Not found in "
                "provided documents"
                not in response
            ):
                (
                    conversation_memory
                    .add_to_memory(
                        query,
                        response,
                    )
                )

            trace.update(
                output={
                    "response_words":
                    len(
                        response.split()
                    ),
                    "response_chars":
                    len(response),
                }
            )

            print(
                "\nLLM Response:\n"
            )

            print(response)

    langfuse.flush()


if __name__ == "__main__":
    main()