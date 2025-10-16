import os
from pypdf import PdfReader

def extract_text_from_pdf(pdf_path: str, max_pages: int = None) -> str:
    """Extract text from a PDF file"""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    reader = PdfReader(pdf_path)
    text = []
    for i, page in enumerate(reader.pages):
        if max_pages and i >= max_pages:
            break
        content = page.extract_text() or ""
        text.append(content)
    return "\n".join(text)