"""This module provides functions to extract and clean text from PDF documents using the PyMuPDF library."""
import pymupdf
import re
import os

class PDFExtractor:
    """A class to extract text from PDF documents."""
    
    def __init__(self, file_path):
        self.file_path = file_path
        self.doc_id = os.path.basename(file_path)

    def clean_text(self, text):
        """Cleans and normalizes the extracted text by removing extra spaces, standalone numbers, and merging broken lines."""
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'^\d+\s*$', '', text, flags=re.MULTILINE)
        text = re.sub(r'\n+', '\n', text)
        lines = text.split('\n')
        merged_lines = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if merged_lines and not merged_lines[-1].endswith(('.', '?', ':', ';')):
                merged_lines[-1] += ' ' + line
            else:
                merged_lines.append(line)
        return '\n'.join(merged_lines).strip()

    def is_heading(self, text):
        """Determines if a given text is a heading based on its length, punctuation, case, and presence of specific keywords."""
        text = text.strip()
        if len(text) > 100:
            return False
        if any(p in text for p in ['.', '?', ':']):
            return False
        if text.isupper():
            return True

        keywords = ["facts", "judgment", "order", "argument"]
        if any(keyword in text.lower() for keyword in keywords):
            return True

        return False

    def normalize_section(self, text):
        """Normalizes section headings to standard categories based on the presence of specific keywords."""
        text = text.lower()

        if "fact" in text:
            return "facts"
        elif "judgment" in text:
            return "judgment"
        elif "order" in text:
            return "order"
        elif "argument" in text:
            return "argument"
        else:
            return "general"

    def split_paragraphs(self, text):
        """Splits the text into paragraphs based on double newlines and identifies sections based on headings.
        """
        raw_parse = re.split(r'\n\s*\n', text)
        paragraphs = []
        current_section = "general"
        para_id = 1

        for para in raw_parse:
            para = para.strip()
            if not para:
                continue

            if self.is_heading(para):
                current_section = self.normalize_section(para)
                continue

            if len(para.split()) > 15:
                paragraphs.append({
                    "paragraph_id": para_id,
                    "section": current_section,
                    "text": para
                })
                para_id += 1

        return paragraphs
    
    def process_pdf(self):
        """Processes the PDF document and returns a list of cleaned paragraphs with section information."""
        doc = pymupdf.open(self.file_path)
        paragraphs = []
        p_id= 1

        for p_num, page in enumerate(doc, start=1): # type: ignore
            text= page.get_text("text")
            cleaned_text= self.clean_text(text)

            page_paras= self.split_paragraphs(cleaned_text)

            for para in page_paras:
                para['paragraph_id'] = p_id
                para['page_num'] = p_num
                paragraphs.append(para)
                p_id += 1
        
        result = {
            "doc_id": self.doc_id,
            "paragraphs": paragraphs,
            "source_type": "pdf"
        }

        return result
