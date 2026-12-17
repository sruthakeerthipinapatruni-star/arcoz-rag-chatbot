from pydantic import BaseModel, Field
from typing import List, Optional

class ChatRequest(BaseModel):
    message: str = Field(..., example="What is the pricing in RFP-2025-001?")
    session_id: Optional[str] = Field(default="default-session", description="Thread ID for conversational state")

class Citation(BaseModel):
    rfp_id: str
    client: str
    source_file: str
    snippet: str

class ChatResponse(BaseModel):
    answer: str
    citations: List[Citation] = []
    session_id: str

class IngestionResponse(BaseModel):
    status: str
    documents_processed: int
    chunks_created: int

class ClaimFinding(BaseModel):
    claim_text: str = Field(..., description="The exact claim or statement found in the uploaded RFP")
    issue: str = Field(..., description="Why this claim is flagged as false, exaggerated, or non-compliant")
    severity: str = Field(..., description="HIGH, MEDIUM, or LOW")

class RFPValidationResponse(BaseModel):
    filename: str
    status: str = Field(..., description="Strictly 'MATCHED' or 'REJECTED'")
    summary: str = Field(..., description="Brief explanation of the validation decision")
    flagged_claims: List[ClaimFinding] = Field(default_factory=list)
    indexed_chunks: int = Field(default=0, description="Chunks indexed (0 if REJECTED)")