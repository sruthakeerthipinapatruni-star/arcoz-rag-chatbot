import os
import re
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from app.rag.vectorstore import get_vectorstore

# A section heading is a line like "7. Commercials, Payment Terms and Support"
SECTION_RE = re.compile(r"(?m)^(?=\d{1,2}\.\s+[A-Z][^\n]{2,90}$)")
HEADING_RE = re.compile(r"^(\d{1,2}\.\s+[^\n]+)")
# Page footers such as "Page 2" or "For training use only..." add no meaning to a chunk
NOISE_RE = re.compile(r"(?im)^(?:page\s+\d+|for training use only\..*)\s*$")
MAX_CHUNK = 900


def extract_metadata_from_text(first_page_text: str, filename: str) -> dict:
    """Extracts RFP ID, Client, and Responding Vendor from the first page text."""
    sep = r"\s*[|:]?\s*"   # table cells may come out as "A | B", "A: B" or "A\nB"
    rfp_match = re.search(r"RFP ID" + sep + r"(RFP-[\w\-]+)", first_page_text, re.IGNORECASE)
    if not rfp_match:   # fallback: any RFP-YYYY-XXX token on the first page
        rfp_match = re.search(r"(RFP-\d{4}-\w+)", first_page_text, re.IGNORECASE)
    if not rfp_match:   # last resort: the file name, e.g. RFP-2025-001_BluePeak_....pdf
        rfp_match = re.search(r"(RFP-\d{4}-\d+)", filename, re.IGNORECASE)
    client_match = re.search(r"Client" + sep + r"([^\n\r\|]+)", first_page_text, re.IGNORECASE)
    vendor_match = re.search(r"(?:Responding vendor|Vendor)" + sep + r"([^\n\r\|]+)", first_page_text, re.IGNORECASE)

    return {
        "rfp_id": rfp_match.group(1).strip().upper() if rfp_match else "UNKNOWN",
        "client": client_match.group(1).strip() if client_match else "UNKNOWN",
        "vendor": vendor_match.group(1).strip() if vendor_match else "UNKNOWN",
        "source": filename
    }


def clean_text(raw: str) -> str:
    text = NOISE_RE.sub("", raw)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_sections(text: str) -> list[tuple[str, str]]:
    """Splits the document into (section title, section text) using the numbered headings."""
    sections = []
    for part in SECTION_RE.split(text):
        part = part.strip()
        if not part:
            continue
        m = HEADING_RE.match(part)
        sections.append((m.group(1).strip() if m else "Document header", part))
    return sections


def _delete_existing(vs, meta: dict) -> None:
    """Remove everything previously indexed for this RFP, so re-uploads replace instead of duplicate."""
    if meta["rfp_id"] != "UNKNOWN":
        where = {"rfp_id": meta["rfp_id"]}
    else:
        where = {"source": meta["source"]}
    try:
        vs.delete(where=where)
    except Exception:
        vs._collection.delete(where=where)


def process_and_index_pdfs(pdf_paths: list[str]) -> tuple[int, int]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=MAX_CHUNK, chunk_overlap=100)
    vs = get_vectorstore()
    total_chunks = 0

    # Oldest first, so if two files carry the same RFP ID the newest file wins
    for pdf_path in sorted(pdf_paths, key=os.path.getmtime):
        reader = PdfReader(pdf_path)
        first_page = reader.pages[0].extract_text() or ""
        meta = extract_metadata_from_text(first_page, os.path.basename(pdf_path))

        full_text = clean_text("\n".join((p.extract_text() or "") for p in reader.pages))

        documents, ids = [], []
        key = meta["rfp_id"] if meta["rfp_id"] != "UNKNOWN" else meta["source"]
        n = 0
        for title, body in split_sections(full_text):
            pieces = [body] if len(body) <= MAX_CHUNK else splitter.split_text(body)
            for piece in pieces:
                # Every chunk carries RFP, client, vendor and section so it is self-explanatory when retrieved
                header = f"[{meta['rfp_id']} | {meta['client']} | {meta['vendor']} | {title}]\n"
                documents.append(Document(page_content=header + piece, metadata={**meta, "section": title}))
                ids.append(f"{key}::{n}")
                n += 1

        if documents:
            _delete_existing(vs, meta)
            vs.add_documents(documents, ids=ids)
            total_chunks += len(documents)

    if hasattr(vs, "persist"):
        vs.persist()

    return len(pdf_paths), total_chunks
