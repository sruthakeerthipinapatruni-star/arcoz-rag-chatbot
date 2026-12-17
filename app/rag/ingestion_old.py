import os
import re
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from app.rag.vectorstore import get_vectorstore

def extract_metadata_from_text(first_page_text: str, filename: str) -> dict:
    """Extracts RFP ID, Client, and Responding Vendor from the first page text."""
    sep = r"\s*[|:]?\s*"   # table cells may come out as "A | B", "A: B" or "A\nB"
    rfp_match = re.search(r"RFP ID" + sep + r"(RFP-[\w\-]+)", first_page_text, re.IGNORECASE)
    if not rfp_match:   # fallback: any RFP-YYYY-XXX token on the first page
        rfp_match = re.search(r"(RFP-\d{4}-\w+)", first_page_text, re.IGNORECASE)
    client_match = re.search(r"Client" + sep + r"([^\n\r\|]+)", first_page_text, re.IGNORECASE)
    vendor_match = re.search(r"(?:Responding vendor|Vendor)" + sep + r"([^\n\r\|]+)", first_page_text, re.IGNORECASE)

    return {
        "rfp_id": rfp_match.group(1).strip() if rfp_match else "UNKNOWN",
        "client": client_match.group(1).strip() if client_match else "UNKNOWN",
        "vendor": vendor_match.group(1).strip() if vendor_match else "UNKNOWN",
        "source": filename
    }

def process_and_index_pdfs(pdf_paths: list[str]) -> tuple[int, int]:
    documents = []
    ids = []
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)

    for pdf_path in pdf_paths:
        reader = PdfReader(pdf_path)
        first_page = reader.pages[0].extract_text() or ""
        meta = extract_metadata_from_text(first_page, os.path.basename(pdf_path))

        full_text = ""
        for i, page in enumerate(reader.pages):
            full_text += f"\n--- Page {i+1} ---\n" + (page.extract_text() or "")

        chunks = text_splitter.split_text(full_text)
        for n, chunk in enumerate(chunks):
            # Prefix each chunk with its RFP/client so retrieval and answers know the source
            header = f"[{meta['rfp_id']} | {meta['client']} | {meta['vendor']}]\n"
            documents.append(Document(page_content=header + chunk, metadata=meta))
            ids.append(f"{meta['source']}::{n}")

    if documents:
        vs = get_vectorstore()
        vs.add_documents(documents, ids=ids)   # same id => overwritten, not duplicated
        if hasattr(vs, 'persist'):
            vs.persist()

    return len(pdf_paths), len(documents)