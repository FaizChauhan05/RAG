import pymupdf
from pathlib import Path


def parse_pdfs(folder_path : str | Path = "./data/research_papers") -> list[dict]:
    documents = []
    for pdf in Path(folder_path).glob("*.pdf"):
        try:
            with pymupdf.open(pdf) as parsed:
                metadata = parsed.metadata or {}
                for page_num, page in enumerate(parsed, start = 1):
                    text = page.get_text("text", sort = True).strip()
            
                    
                    documents.append({
                        "filename" : pdf.name, 
                        "page" : page_num,
                        "text" : text,
                        "metadata" : {
                            "title": metadata.get("title") or pdf.stem,
                            "author": metadata.get("author") or "Unkown",
                            "subject": metadata.get("subject") or ""
                        },
                    })
        except Exception as e:
            print(f"Skipping {pdf.name}: {e}")
        
    return documents
if __name__ == "__main__":
    
    pages = parse_pdfs()
    print(f"Extracted {len(pages)} non_empty pages")