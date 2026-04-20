from data_ingestion.data_chunking import DocumentChunker
from data_ingestion.pdf_extractor import PDFExtractor
from embedding import EmbeddingGenerator, MODEL
from vector_db import VectorDatabase
from reranker import Reranker
from llm_response import LLMResponse
from memory import ConversationMemory

from CONFIG import FILE_PATH, TOP_K, TOP_N, OLLAMA_MODEL, CONTEXT_WINDOW, MAX_TOKENS_CONTEXT

import re

# PDF processing and chunking
pdf_extractor = PDFExtractor(FILE_PATH)
document = pdf_extractor.process_pdf()
chunker = DocumentChunker()
chunks = chunker.create_chunks(document)

# Embedding generation
embedding_generator = EmbeddingGenerator()
embeddings = embedding_generator.get_embedding(chunks)

# Vector database operations
vector_db = VectorDatabase(MODEL)
index = vector_db.build_index(embeddings)
metadata = vector_db.store_metadata(chunks)


def is_follow_up(query):
    """
    Detect likely follow-up queries
    """
    follow_up_keywords = [
        "more", "additional", "further", "clarify", "expand",
        "elaborate", "details", "why", "how", "what else",
        "it", "that", "this", "they", "those", "above",
        "he", "she", "him", "her", "his", "their"
    ]

    q = query.lower()
    return any(word in q for word in follow_up_keywords)


def replace_pronouns(query, entity):
    """
    Replace pronouns with entity name
    """
    pronouns = r'\b(he|she|him|her|his|they|them|their|it)\b'
    return re.sub(pronouns, entity, query, flags=re.IGNORECASE)


def enhance_query(query, conversation_memory):
    """
    Entity-aware follow-up query rewriting
    """

    if not is_follow_up(query):
        return query

    last_entity = conversation_memory.get_last_entity()

    if not last_entity:
        return query

    enhanced = replace_pronouns(query, last_entity) # Replace pronouns with last entity for better retrieval

    if enhanced == query:
        enhanced = f"{query} regarding {last_entity}"

    return enhanced


def main(query):
    """Main function to handle the legal query, retrieve relevant information, and generate a response using the LLM."""
    # Conversation memory
    conversation_memory = ConversationMemory(max_length=CONTEXT_WINDOW)

    while True:
        if query.lower() in ["exit", "quit"]:
            print("Exiting the application.")
            exit()

        enhanced_query = enhance_query(query, conversation_memory)

        results = vector_db.search(enhanced_query, index, metadata, TOP_K)

        reranker = Reranker()
        top_results = reranker.rerank(enhanced_query, results, TOP_N)

        context = reranker.build_context(top_results, context_length=MAX_TOKENS_CONTEXT)

        if not context.strip():
            print("I don't have enough information in the provided documents.")
            continue

        memory_context = conversation_memory.get_context()

        llm_response = LLMResponse(OLLAMA_MODEL)
        response = llm_response.generate_response(enhanced_query, context, memory_context)

        if "Not found in provided documents" not in response:
            conversation_memory.add_to_memory(query, response)

        print("\nLLM Response:")
        print(response)

        query = input("\nEnter next query (or 'exit'): ")


if __name__ == "__main__":
    user_query = input("Enter your legal query (or type 'exit' to quit): ")
    
    main(user_query)