from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader, Docx2txtLoader
from langchain_core.documents import Document
from PIL import Image
import pytesseract


def load_file(file_path: str):

    path = Path(file_path)
    extension = path.suffix.lower()

    # PDF
    if extension == ".pdf":
        loader = PyMuPDFLoader(str(path))
        return loader.load()

    # DOCX
    if extension == ".docx":
        loader = Docx2txtLoader(str(path))
        return loader.load()

    # Images
    if extension in [".jpg", ".jpeg", ".png"]:
        image = Image.open(path)
        text = pytesseract.image_to_string(image)
        return [Document(page_content=text, metadata={"source": str(path)})]

    print(f"Unsupported file: {file_path}")

    return []
