# ─────────────────────────────────────────────
#  utils.py  –  Helper functions
# ─────────────────────────────────────────────
"""
Shared utility functions used across the project.
"""

import re
import logging
from pathlib import Path
from typing import List

# ── Logging ──────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("healthcare_rag")


# ─────────────────────────────────────────────
#  Text helpers
# ─────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Remove excessive whitespace and non-printable characters."""
    text = re.sub(r"\s+", " ", text)          # collapse whitespace
    text = re.sub(r"[^\x20-\x7E\n]", "", text)  # strip non-ASCII
    return text.strip()


def is_medical_query(query: str) -> bool:
    """
    Lightweight heuristic: does the query look health / medical related?
    Returns True  → add disclaimer to response.
    Returns False → plain answer.
    """
    medical_keywords = [
        # symptoms
        "symptom", "fever", "pain", "ache", "nausea", "fatigue", "cough",
        "headache", "dizziness", "rash", "swelling", "bleeding", "shortness",
        # diseases / conditions
        "disease", "disorder", "syndrome", "cancer", "diabetes", "infection",
        "hypertension", "asthma", "allergy", "arthritis", "depression",
        "anxiety", "covid", "flu", "pneumonia", "tumor", "diagnosis",
        # medications / treatment
        "medicine", "medication", "drug", "dose", "dosage", "treatment",
        "therapy", "surgery", "vaccine", "antibiotic", "prescription",
        # anatomy
        "heart", "lung", "liver", "kidney", "brain", "blood", "bone",
        "muscle", "nerve", "hormone", "insulin", "cholesterol",
        # health concepts
        "health", "medical", "clinical", "patient", "doctor", "hospital",
        "nurse", "physician", "specialist", "lab", "test", "scan", "mri",
    ]
    query_lower = query.lower()
    return any(kw in query_lower for kw in medical_keywords)


def add_medical_disclaimer(response: str) -> str:
    """Append a safe-use disclaimer to medical responses."""
    disclaimer = (
        "\n\n---\n"
        "⚕️ **Medical Disclaimer:** This information is for educational "
        "purposes only and does **not** constitute medical advice. Always "
        "consult a qualified healthcare professional for diagnosis, "
        "treatment, or any health-related decisions."
    )
    return response + disclaimer


def format_sources(docs: list) -> str:
    """Format retrieved source documents for display in the UI."""
    if not docs:
        return ""
    lines = ["\n\n📚 **Sources used:**"]
    seen = set()
    for doc in docs:
        src = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "")
        label = f"• {Path(src).name}" + (f"  (page {page})" if page != "" else "")
        if label not in seen:
            lines.append(label)
            seen.add(label)
    return "\n".join(lines)


# ─────────────────────────────────────────────
#  File helpers
# ─────────────────────────────────────────────

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def is_supported_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in SUPPORTED_EXTENSIONS


def save_uploaded_file(uploaded_file, save_dir: str = "uploaded_docs") -> str:
    """Persist a Streamlit UploadedFile to disk; return the saved path."""
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    dest = save_path / uploaded_file.name
    with open(dest, "wb") as f:
        f.write(uploaded_file.getbuffer())
    logger.info(f"Saved uploaded file → {dest}")
    return str(dest)
