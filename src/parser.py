import fitz
import os

def parse_resume(file_path: str) -> dict:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        text = _parse_pdf(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    return {
        "file_path": file_path,
        "file_name": os.path.basename(file_path),
        "raw_text": text,
        "char_count": len(text),
        "word_count": len(text.split())
    }

def _parse_pdf(file_path: str) -> str:
    doc = fitz.open(file_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text.strip()

def parse_multiple_resumes(folder_path: str) -> list:
    results = []
    supported = (".pdf",)
    for file in os.listdir(folder_path):
        if file.lower().endswith(supported):
            full_path = os.path.join(folder_path, file)
            try:
                result = parse_resume(full_path)
                results.append(result)
                print(f"Parsed: {file} — {result['word_count']} words")
            except Exception as e:
                print(f"Failed to parse {file}: {e}")
    return results