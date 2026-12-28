from pathlib import Path

import pymupdf
from docx import Document  # uv add python-docx


def load_file(file_path: Path) -> list[dict]:
    ext = file_path.suffix.lower()
    pages = []

    if ext == ".pdf":
        doc = pymupdf.open(file_path)
        for i, page in enumerate(doc, start=1):
            pages.append({
                "filename": file_path.name,
                "page": i,
                "text": page.get_text(),
            })

    elif ext in (".txt", ".md"):
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        pages.append({
            "filename": file_path.name,
            "page": 1,
            "text": text,
        })

    elif ext == ".docx":
        doc = Document(file_path)
        full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        pages.append({
            "filename": file_path.name,
            "page": 1,
            "text": full_text,
        })

    return pages