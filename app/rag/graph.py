import re
from typing import TypedDict, List
from langchain_openai import ChatOpenAI
from langchain.schema import Document, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from app.config import settings
from app.rag.vectorstore import get_vectorstore, list_rfps
from app.schemas import Citation

RFP_ID_RE = re.compile(r"RFP-\d{4}-\d+", re.IGNORECASE)

# Questions about fees, security or timelines always pull in that section of every targeted RFP.
# Vendors word things differently ("pilot fee" vs "implementation fee"), so similarity alone can miss the section.
SECTION_BOOSTS = [
    (re.compile(r"\$|\b(?:fees?|prices?|pricing|costs?|quot\w*|payment|monthly|one-time|implementation|transition|commercials?)\b", re.I), "commercial"),
    (re.compile(r"\b(?:secur\w*|complian\w*|encrypt\w*|pci|iso|soc2?)\b", re.I), "security"),
    (re.compile(r"\b(?:timeline|schedule|phases?|weeks?|rollout|duration)\b", re.I), "implementation plan"),
]

def _section_chunks(vs, rfp_id: str, keyword: str) -> list:
    """All chunks of one RFP whose section title contains the keyword."""
    data = vs.get(where={"rfp_id": rfp_id}, include=["documents", "metadatas"])
    return [Document(page_content=t, metadata=m)
            for t, m in zip(data["documents"], data["metadatas"])
            if keyword in (m.get("section") or "").lower()]

class AgentState(TypedDict):
    question: str
    documents: List[dict]
    answer: str
    citations: List[Citation]

def get_grok_llm():
    return ChatOpenAI(
        model=settings.GROK_MODEL,
        api_key=settings.GROK_API_KEY,
        base_url=settings.GROK_BASE_URL,
        temperature=0.0
    )

def _pick_target_rfps(question: str, rfps: list[dict]) -> list[dict]:
    """Which RFPs should be searched? The ones the question names, otherwise ALL of them."""
    ids = {m.upper() for m in RFP_ID_RE.findall(question)}
    targets = [r for r in rfps if r["rfp_id"].upper() in ids]
    if targets:
        return targets

    q = question.lower()
    def named(r):
        for full in (r["vendor"], r["client"]):
            first = full.split()[0].lower() if full and full != "UNKNOWN" else ""
            if full.lower() in q or (len(first) >= 5 and re.search(rf"\b{re.escape(first)}\b", q)):
                return True
        return False
    targets = [r for r in rfps if named(r)]
    return targets or rfps          # no name mentioned -> cross-document question -> every RFP

def retrieve_docs(state: AgentState) -> dict:
    vs = get_vectorstore()
    question = state["question"]
    rfps = list_rfps()

    if rfps:
        targets = _pick_target_rfps(question, rfps)
        per_rfp_k = 4 if len(targets) > 1 else 8
        raw = []
        for r in targets:           # search inside each RFP, so no RFP can be crowded out by the others
            raw.extend(vs.similarity_search(question, k=per_rfp_k, filter={"rfp_id": r["rfp_id"]}))
        for pattern, keyword in SECTION_BOOSTS:
            if pattern.search(question):
                for r in targets:
                    raw.extend(_section_chunks(vs, r["rfp_id"], keyword))
    else:
        raw = vs.similarity_search(question, k=8)

    seen, docs, citations, cited = set(), [], [], set()
    for doc in raw:
        key = doc.page_content.strip()
        if key in seen:
            continue
        seen.add(key)
        docs.append({"content": doc.page_content, "metadata": doc.metadata})

        cite_key = (doc.metadata.get("rfp_id"), doc.metadata.get("section"))
        if cite_key not in cited:
            cited.add(cite_key)
            body = doc.page_content.split("\n", 1)[-1]      # drop the [RFP | client | vendor | section] header
            citations.append(Citation(
                rfp_id=doc.metadata.get("rfp_id", "N/A"),
                client=doc.metadata.get("client", "N/A"),
                source_file=doc.metadata.get("source", "N/A"),
                snippet=f"{doc.metadata.get('section', '')}: " + body[:150] + "..."
            ))
    return {"documents": docs, "citations": citations}


def generate_answer(state: AgentState) -> dict:
    llm = get_grok_llm()

    groups = {}
    for d in state["documents"]:
        m = d["metadata"]
        groups.setdefault((m.get("rfp_id"), m.get("client"), m.get("vendor")), []).append(d["content"])

    context = "\n\n".join(
        f"===== {rid} | Client: {client} | Vendor: {vendor} =====\n" + "\n\n".join(chunks)
        for (rid, client, vendor), chunks in groups.items()
    )
    covered = "; ".join(f"{rid} ({vendor})" for (rid, _, vendor) in groups)

    system_prompt = (
        "You are a professional GenAI RFP analyst working for a bank. The context contains excerpts from several "
        "RFP responses; each block is labelled with its RFP ID, client and vendor.\n"
        "Rules:\n"
        "1. Use ONLY the context. If the answer is not in the context, say you cannot find it in the documents.\n"
        "2. For questions such as 'which vendors', 'any', 'all', 'compare', 'rank', 'above' or 'below', go through EVERY "
        "RFP block one by one, note the relevant figure for each, and only then give the final answer.\n"
        "3. Keep one-time fees (implementation, transition, pilot) separate from recurring monthly fees. "
        "Never treat a one-time fee as a monthly fee.\n"
        "4. When a threshold is given, compare each figure with it explicitly. Include only the vendors that truly pass.\n"
        "5. If an RFP has no figure for what was asked (for example it has no monthly fee), say so for that RFP "
        "instead of skipping it.\n"
        "6. Always cite the RFP ID, client and vendor for every fact.\n"
        "7. FORMAT: write in plain, natural language using short bullet points. Start with one direct sentence that "
        "answers the question, then give one bullet per vendor, each written as a normal sentence "
        "(for example: '- <Vendor> (<RFP ID>, <Client>) quotes <amount> for <what>.'). "
        "If useful, finish with one short bullet naming the vendors that did not qualify and why. "
        "Do NOT use tables, pipe characters, headings or bold text. Put every bullet on its own line starting with '- '."
    )
    user_prompt = (
        f"RFPs included in the context: {covered}\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {state['question']}"
    )

    response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
    # Return both the answer and keep the retrieved citations intact
    return {"answer": response.content, "citations": state.get("citations", [])}

# Compile LangGraph
workflow = StateGraph(AgentState)
workflow.add_node("retrieve", retrieve_docs)
workflow.add_node("generate", generate_answer)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

rag_app = workflow.compile()
