from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

def create_pdf(file_path: Path, lines: list[str]):
    file_path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(file_path), pagesize=letter)
    width, height = letter
    y = height - 50

    for line in lines:
        if line.startswith("# "):
            c.setFont("Helvetica-Bold", 13)
            c.drawString(50, y, line[2:])
            y -= 22
        elif line.startswith("## "):
            c.setFont("Helvetica-Bold", 11)
            c.drawString(50, y, line[3:])
            y -= 18
        else:
            c.setFont("Helvetica", 10)
            c.drawString(50, y, line)
            y -= 15

        if y < 60:
            c.showPage()
            y = height - 50

    c.save()
    print(f"Created: {file_path}")

# 1. Official Bank Master Rules Document
bank_rules_content = [
    "# ARKOZ BANKING GROUP - MASTER RFP COMPLIANCE & VALIDATION RULES",
    "Document ID: POL-ARKOZ-2025-V1",
    "Effective Date: January 1, 2025",
    "",
    "## 1. Mandatory Document Identification Headers",
    "- Every proposal must clearly state an RFP ID in the format RFP-YYYY-XXX.",
    "- Every proposal must explicitly list both the 'Client:' name and 'Vendor:' name in the header.",
    "",
    "## 2. Financial & Commercial Thresholds",
    "- Maximum One-Time Implementation / Transition Fee: Must not exceed $300,000 USD.",
    "- Maximum Monthly Recurring Fee: Must not exceed $60,000 USD.",
    "- Flash Claim Rule: Proposals claiming '$0 implementation fee' or '100% free enterprise licensing'",
    "  without conditions must be flagged as predatory/unrealistic marketing claims and REJECTED.",
    "",
    "## 3. Service Level Agreements (SLA) & Technical Realism",
    "- Monthly Service Availability Target: Must fall strictly between 99.5% and 99.99%.",
    "- Flash Claim Rule: Any vendor claiming '100% uptime', 'zero downtime ever', or 'infinite availability'",
    "  must be flagged as a HIGH severity false technical claim and REJECTED.",
    "- Severity-1 Incident Response Time: Must be acknowledged within 15 to 60 minutes.",
    "- Severity-1 Restoration Time: Target restoration must be between 1 hour and 8 hours.",
    "- Flash Claim Rule: Claims of '0-second instant recovery' or 'zero-latency globally' are REJECTED.",
    "",
    "## 4. Implementation & Pilot Timelines",
    "- Enterprise Pilot / Rollout Duration: Must be realistic, requiring a minimum of 4 weeks",
    "  and a maximum of 24 weeks.",
    "- Flash Claim Rule: Any claim promising 'instant 1-day full bank deployment' or 'zero-day migration'",
    "  must be flagged as HIGH severity and REJECTED.",
    "",
    "## 5. Cybersecurity & Data Compliance",
    "- Vendors must comply with SOC2 Type II or ISO 27001 standards.",
    "- Flash Claim Rule: Claims of '100% unhackable systems' or 'quantum-immune zero-risk security'",
    "  are prohibited and must result in immediate REJECTION."
]

# 2. Sample Valid RFP (Should return MATCHED)
valid_rfp_content = [
    "# PROPOSAL SUBMISSION: RFP-2025-006",
    "RFP-2025-006",
    "Client: Horizon Financial Corp",
    "Vendor: Silverline Cloud Solutions",
    "",
    "## 1. Executive Summary",
    "Silverline Cloud Solutions proposes a managed treasury analytics portal for Horizon Financial Corp.",
    "All infrastructure complies with ISO 27001 and SOC2 Type II banking regulations.",
    "",
    "## 2. Commercial Pricing Schedule",
    "- One-Time Implementation Fee: $145,000 USD",
    "- Monthly Recurring Support & Licensing Fee: $29,000 USD",
    "",
    "## 3. Service Level Agreements (SLA)",
    "- Monthly System Availability Target: 99.95% uptime measured monthly.",
    "- Severity-1 Critical Incident Response: Acknowledgment within 15 minutes.",
    "- Severity-1 Target Restoration: Within 4 hours of incident declaration.",
    "",
    "## 4. Delivery & Pilot Timeline",
    "- A 6-week structured pilot across 5 regional branches, followed by a 10-week full production rollout."
]

# 3. Sample Flash-Claims RFP (Should return REJECTED)
flash_rfp_content = [
    "# PROPOSAL SUBMISSION: RFP-2025-007",
    "RFP-2025-007",
    "Client: Horizon Financial Corp",
    "Vendor: HyperAI Quantum Systems",
    "",
    "## 1. Executive Summary",
    "HyperAI Quantum Systems offers our proprietary 100% unhackable banking core.",
    "Our neural engine eliminates all cyber threats permanently with zero security risk.",
    "",
    "## 2. Commercial Pricing Schedule",
    "- One-Time Implementation Fee: $450,000 USD (Exceeds bank cap)",
    "- Special Promo: $0 free lifetime licensing with zero hidden costs forever!",
    "",
    "## 3. Service Level Agreements (SLA)",
    "- Monthly System Availability Target: 100% guaranteed uptime with zero downtime ever.",
    "- Severity-1 Incident Recovery: 0-second instant self-healing recovery with zero latency.",
    "",
    "## 4. Delivery & Pilot Timeline",
    "- Full enterprise migration and pilot completed in just 1 day (24-hour instant deployment)."
]

if __name__ == "__main__":
    create_pdf(Path("data/rules/bank_master_rules.pdf"), bank_rules_content)
    create_pdf(Path("data/sample_valid_rfp.pdf"), valid_rfp_content)
    create_pdf(Path("data/sample_flash_claims_rfp.pdf"), flash_rfp_content)