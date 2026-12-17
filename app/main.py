import os
import shutil
from pathlib import Path
from fastapi import FastAPI, BackgroundTasks, HTTPException, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from app.config import settings
from app.schemas import ChatRequest, ChatResponse, IngestionResponse, RFPValidationResponse
from app.rag.graph import rag_app
from app.rag.s3_service import S3Service
from app.rag.ingestion import process_and_index_pdfs
from app.rag.vectorstore import reset_vectorstore, list_rfps
from app.rag.validator import validate_rfp_document

app = FastAPI(title="Arcoz-Banking RAG Chatbot POC")

# Mount UI assets
app.mount("/static", StaticFiles(directory="app/static"), name="static")

s3_service = S3Service()

@app.get("/")
def read_root():
    return FileResponse("app/static/index.html")

@app.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest, background_tasks: BackgroundTasks):
    # Execute LangGraph pipeline
    initial_state = {"question": request.message, "documents": [], "answer": "", "citations": []}
    result = rag_app.invoke(initial_state)

    # Log to S3 in background without blocking response latency
    background_tasks.add_task(
        s3_service.log_chat_audit,
        session_id=request.session_id,
        query=request.message,
        answer=result["answer"],
        citations=[c.model_dump() for c in result["citations"]]
    )

    return ChatResponse(
        answer=result["answer"],
        citations=result["citations"],
        session_id=request.session_id
    )

@app.post("/api/ingest/s3", response_model=IngestionResponse)
def trigger_s3_ingest():
    """Syncs synthetic PDFs stored in S3 bucket and updates vector index."""
    downloaded = s3_service.download_rfp_docs(settings.LOCAL_TEMP_DIR)
    num_docs, num_chunks = process_and_index_pdfs(downloaded)
    return IngestionResponse(
        status="Success",
        documents_processed=num_docs,
        chunks_created=num_chunks
    )

@app.post("/api/ingest/upload", response_model=IngestionResponse)
async def upload_and_ingest(file: UploadFile = File(...)):
    """Allows uploading individual PDFs directly through the browser UI."""
    file_path = os.path.join(settings.LOCAL_TEMP_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())
    
    num_docs, num_chunks = process_and_index_pdfs([file_path])
    return IngestionResponse(
        status="Success",
        documents_processed=num_docs,
        chunks_created=num_chunks
    )


@app.post("/api/validate-upload", response_model=RFPValidationResponse)
def upload_and_validate_rfp(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    temp_path = Path(settings.LOCAL_TEMP_DIR) / Path(file.filename).name
    temp_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Save uploaded file locally
        with temp_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Run False/Flash Claim Validation
        validation_result = validate_rfp_document(str(temp_path), file.filename)

        # Only index into ChromaDB if MATCHED
        if validation_result.status == "MATCHED":
            _, num_chunks = process_and_index_pdfs([str(temp_path)])
            validation_result.indexed_chunks = num_chunks
        else:
            # Remove rejected file from temp_docs so it doesn't pollute future syncs
            temp_path.unlink(missing_ok=True)

        return validation_result
    except HTTPException:
        raise
    except Exception as e:
        temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=str(e))

    
@app.get("/api/rfps")
def list_indexed_rfps():
    """Sanity check: which RFPs are currently indexed (expect one entry per RFP ID)."""
    return {"rfps": list_rfps()}

@app.post("/api/ingest/reindex", response_model=IngestionResponse)
def reindex_local():
    """Wipes the vector index and rebuilds it from the PDFs in LOCAL_TEMP_DIR only (S3 is not touched)."""
    reset_vectorstore()
    pdfs = sorted(str(p) for p in Path(settings.LOCAL_TEMP_DIR).glob("*.pdf"))
    num_docs, num_chunks = process_and_index_pdfs(pdfs)
    return IngestionResponse(status="Success", documents_processed=num_docs, chunks_created=num_chunks)


@app.get("/health")
def health_check():
    return {"status": "healthy"}