# src/file_reader.py
import os
from PyPDF2 import PdfReader
from docx import Document

def read_document(filepath):
    """Extracts text from TXT, PDF, and DOCX files."""
    ext = os.path.splitext(filepath)[1].lower()
    try:
        if ext == '.txt':
            with open(filepath, 'r', encoding='utf-8') as f:
                return f.read()
        elif ext == '.pdf':
            reader = PdfReader(filepath)
            # Extract text from all pages
            text = ""
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            return text
        elif ext == '.docx':
            doc = Document(filepath)
            return "\n".join([para.text for para in doc.paragraphs])
        else:
            return ""
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return ""