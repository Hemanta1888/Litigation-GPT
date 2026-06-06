from data_ingestion.data_chunking import DocumentChunker
from data_ingestion.pdf_extractor import PDFExtractor

from embedding import EmbeddingGenerator, MODEL
from vector_db import VectorDatabase

from CONFIG import FILE_PATH

pdf_extractor = PDFExtractor(FILE_PATH)
document = pdf_extractor.process_pdf()

chunker = DocumentChunker()
chunks = chunker.create_chunks(document)

embedding_generator = EmbeddingGenerator()
embeddings = embedding_generator.get_embedding(chunks)

vector_db = VectorDatabase(MODEL)

index = vector_db.build_index(embeddings)
metadata = vector_db.store_metadata(chunks)

vector_db.save_index(index, "embedding_data/vector.index")
vector_db.save_metadata(metadata, "embedding_data/metadata.pkl")

print("Ingestion completed successfully.")