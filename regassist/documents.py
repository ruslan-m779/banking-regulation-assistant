"""Download the source PDFs and cut them into chunks that remember their page."""
import json
import re
import urllib.request
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "data" / "pdf"

CHUNK_CHARS = 1200
OVERLAP_CHARS = 200


def load_sources() -> list[dict]:
    return json.loads((ROOT / "data" / "sources.json").read_text())


def download(source: dict) -> Path:
    path = PDF_DIR / f"{source['id']}.pdf"
    if not path.exists():
        PDF_DIR.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(source["url"], headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            content = response.read()
        if not content.startswith(b"%PDF"):
            raise RuntimeError(f"{source['url']} did not return a PDF")
        path.write_bytes(content)
    return path


def clean(text: str) -> str:
    """Undo line breaks from the PDF layout but keep paragraph breaks."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    return re.sub(r" {2,}", " ", text).strip()


def split_pages(pages: list[str], source: dict) -> list[Document]:
    """Split page by page, so that every chunk belongs to exactly one page."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_CHARS,
        chunk_overlap=OVERLAP_CHARS,
        separators=["\n\n", ". ", " ", ""],
    )
    chunks = []
    for page_number, page in enumerate(pages, start=1):
        for i, text in enumerate(splitter.split_text(clean(page))):
            chunks.append(
                Document(
                    id=f"{source['id']}-p{page_number}-{i}",
                    page_content=text,
                    metadata={"source": source["id"], "title": source["title"], "page": page_number},
                )
            )
    return chunks


def load_chunks() -> list[Document]:
    chunks = []
    for source in load_sources():
        reader = PdfReader(download(source))
        chunks += split_pages([page.extract_text() or "" for page in reader.pages], source)
    return chunks
