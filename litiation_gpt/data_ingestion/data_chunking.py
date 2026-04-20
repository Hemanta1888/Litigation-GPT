"""
This Module is responsible for chunking the extracted document into smaller pieces based on token limits, sections, and paragraphs.
"""
from CONFIG import MAX_TOKENS, OVERLAP_PARAGRAPH

class DocumentChunker:
    """Class to handle the chunking of documents based on token limits and sections."""
    def __init__(self):
        self.MAX_TOKENS = MAX_TOKENS
        self.OVERLAP_PARAGRAPH = OVERLAP_PARAGRAPH

    def estimate_tokens(self, text):
        """Estimate the number of tokens in a given text"""
        return len(text.split())

    def split_large_paragraph(self, paragraph, max_tokens=None):
        """Split a large paragraph into smaller chunks based on token limits"""

        if max_tokens is None:
            max_tokens = self.MAX_TOKENS

        words = paragraph["text"].split()
        chunks = []
        start = 0

        while start < len(words):
            end = start + max_tokens
            chunk_words = words[start:end]

            chunks.append({
                "text": " ".join(chunk_words),
                "section": paragraph["section"],
                "page_num": paragraph["page_num"],
                "paragraph_id": paragraph["paragraph_id"]
            })

            start = end

        return chunks

    def create_chunks(self, document):
        """Create chunks from the document based on token limits, paragraphs, and sections"""
        chunks = []
        current_chunk = []
        chunk_id = 1
        current_tokens = 0
        current_section = None

        paragraphs = document["paragraphs"]

        for paragraph in paragraphs:
            paragraph_tokens = self.estimate_tokens(paragraph["text"])

            if paragraph_tokens > self.MAX_TOKENS:
                split_chunks = self.split_large_paragraph(paragraph)

                for split_chunk in split_chunks:
                    chunks.append({
                        "chunk_id": f"{document['doc_id']}_chunk_{chunk_id}",
                        "text": split_chunk["text"],
                        "section": split_chunk["section"],
                        "para_range": f"{split_chunk['paragraph_id']}-{split_chunk['paragraph_id']}",
                        "page_range": f"{split_chunk['page_num']}-{split_chunk['page_num']}"
                    })
                    chunk_id += 1

                continue

            if current_section and paragraph["section"] != current_section:
                self.finalize_chunk(document, chunks, current_chunk, chunk_id)
                chunk_id += 1

                current_chunk = []
                current_tokens = 0

            if current_tokens + paragraph_tokens > self.MAX_TOKENS:
                self.finalize_chunk(document, chunks, current_chunk, chunk_id)
                chunk_id += 1

                if self.OVERLAP_PARAGRAPH > 0:
                    current_chunk = current_chunk[-self.OVERLAP_PARAGRAPH:]
                else:
                    current_chunk = []
                current_tokens = sum(self.estimate_tokens(para["text"]) for para in current_chunk)

            current_chunk.append(paragraph)
            current_tokens += paragraph_tokens
            current_section = paragraph["section"]


        if current_chunk:
            self.finalize_chunk(document, chunks, current_chunk, chunk_id)

        return chunks

    def finalize_chunk(self, document, chunks, current_chunk, chunk_id):
        """Finalize the current chunk and add it to the list of chunks"""
        if not current_chunk:
            return

        text = "\n\n".join([para["text"] for para in current_chunk])

        if len(text.split()) < 50:
            return

        para_ids = [para["paragraph_id"] for para in current_chunk]
        page_nums = [para["page_num"] for para in current_chunk]

        chunk = {
            "chunk_id": f"{document['doc_id']}_chunk_{chunk_id}",
            "text": text,
            "section": current_chunk[0]["section"],
            "para_range": f"{min(para_ids)}-{max(para_ids)}",
            "page_range": f"{min(page_nums)}-{max(page_nums)}"
        }

        chunks.append(chunk)


# from pdf_extractor import PDFExtractor

# pdf_extractor = PDFExtractor("../litiation_gpt/data/case.pdf")
# document_chunker = DocumentChunker()
# doc = pdf_extractor.process_pdf()
# chunks = document_chunker.create_chunks(doc)


# print(json.dumps(chunks, indent=2))