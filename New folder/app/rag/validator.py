import json
from pypdf import PdfReader
from langchain.schema import SystemMessage, HumanMessage
from app.rag.graph import get_grok_llm
from app.rag.vectorstore import get_vectorstore
from app.schemas import RFPValidationResponse, ClaimFinding

def validate_rfp_document(file_path: str, filename: str) -> RFPValidationResponse:
    # 1. Extract text from the uploaded PDF
    reader = PdfReader(file_path)
    full_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"

    if not full_text.strip():
        return RFPValidationResponse(
            filename=filename,
            status="REJECTED",
            summary="The uploaded PDF contains no readable text layer.",
            flagged_claims=[],
            indexed_chunks=0
        )

    # 2. Retrieve reference policy/RFP chunks from ChromaDB for baseline comparison
    vs = get_vectorstore()
    reference_docs = vs.similarity_search(full_text[:1000], k=3)
    reference_context = "\n\n".join([d.page_content for d in reference_docs])

    # 3. Prompt the LLM to detect false or flashy claims
    llm = get_grok_llm()
    system_prompt = (
        "You are a Senior Banking RFP Compliance Auditor. Analyze the uploaded RFP document for "
        "false claims, flashy/unrealistic guarantees, or policy violations.\n\n"
        "Flag a claim as a violation if it includes:\n"
        "1. Unrealistic technical guarantees (e.g., '100% uptime', 'zero latency', '0-minute SLA recovery', '100% unhackable').\n"
        "2. Contradictions against the Reference Baseline Context (e.g., mismatched fees, fake certifications, or impossible pilot timelines like 1-day enterprise deployment).\n"
        "3. Missing mandatory headers (must include RFP ID, Client, and Vendor).\n\n"
        "Return ONLY valid JSON matching this exact structure:\n"
        "{\n"
        '  "status": "MATCHED" or "REJECTED",\n'
        '  "summary": "1-2 sentence audit conclusion",\n'
        '  "flagged_claims": [\n'
        '    {"claim_text": "exact quote", "issue": "reason it is false/flashy", "severity": "HIGH"}\n'
        "  ]\n"
        "}\n"
        "Rule: If ANY HIGH severity false/flashy claim is detected, status MUST be 'REJECTED'."
    )

    user_prompt = (
        f"Reference Baseline Context:\n{reference_context}\n\n"
        f"Uploaded RFP Document ({filename}):\n{full_text[:6000]}"
    )

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ])

    # 4. Parse JSON safely
    raw_content = (response.content or "").strip()
    # Reasoning models may wrap JSON in prose/code fences: grab the outermost {...}
    start, end = raw_content.find("{"), raw_content.rfind("}")
    if start != -1 and end > start:
        raw_content = raw_content[start:end + 1]

    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError:
        parsed = {
            "status": "REJECTED",
            "summary": "Validation parser failed to confirm compliance structure.",
            "flagged_claims": []
        }

    findings = []
    for item in parsed.get("flagged_claims", []) or []:
        if isinstance(item, dict):
            findings.append(ClaimFinding(
                claim_text=str(item.get("claim_text", "")),
                issue=str(item.get("issue", "")),
                severity=str(item.get("severity", "MEDIUM")).upper(),
            ))
    status = str(parsed.get("status", "REJECTED")).upper()
    if status not in ["MATCHED", "REJECTED"]:
        status = "REJECTED"

    return RFPValidationResponse(
        filename=filename,
        status=status,
        summary=parsed.get("summary", "Validation complete."),
        flagged_claims=findings,
        indexed_chunks=0
    )