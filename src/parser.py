"""Extract text from uploaded job postings (TXT, PDF, DOCX, PNG/JPG) and auto-parse fields.

Allows users to paste a single raw job posting or upload a document/screenshot instead of
manually filling out 15 separate metadata fields.
"""

from __future__ import annotations

import io
import re
from functools import lru_cache
from typing import Any

# Section heading patterns used to split unstructured job ad text into EMSCAD fields
SECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "company_profile",
        re.compile(
            r"^\s*(?:about\s+(?:us|the\s+company|our\s+company)|company\s+(?:profile|overview|description)|who\s+we\s+are)\s*:?\s*$",
            re.IGNORECASE,
        ),
    ),
    (
        "description",
        re.compile(
            r"^\s*(?:job\s+description|about\s+the\s+role|role\s+overview|position\s+summary|overview|key\s+(?:duties|responsibilities)|responsibilities(?:\s+and\s+tasks)?|what\s+you(?:'ll|\s+will)\s+do)\s*:?\s*$",
            re.IGNORECASE,
        ),
    ),
    (
        "requirements",
        re.compile(
            r"^\s*(?:requirements|qualifications(?:\s+and\s+skills)?|skills(?:\s+and\s+experience)?|what\s+we(?:'re|\s+are)\s+looking\s+for|must\s+have|eligibility|who\s+you\s+are|education(?:\s+and\s+experience)?)\s*:?\s*$",
            re.IGNORECASE,
        ),
    ),
    (
        "benefits",
        re.compile(
            r"^\s*(?:benefits|perks(?:\s+and\s+benefits)?|what\s+we\s+offer|we\s+offer|compensation(?:\s+and\s+benefits)?|why\s+join\s+us)\s*:?\s*$",
            re.IGNORECASE,
        ),
    ),
]

INLINE_LABEL_PATTERNS: dict[str, re.Pattern[str]] = {
    "title": re.compile(r"^\s*(?:job\s+title|role|position|title)\s*[:\-]\s*(.+)$", re.IGNORECASE),
    "location": re.compile(r"^\s*(?:location|job\s+location|place|city|based\s+in)\s*[:\-]\s*(.+)$", re.IGNORECASE),
    "salary_range": re.compile(
        r"^\s*(?:salary(?:\s+range)?|compensation|pay(?:\s+rate)?|ctc|package)\s*[:\-]\s*(.+)$",
        re.IGNORECASE,
    ),
    "industry": re.compile(r"^\s*(?:industry|sector)\s*[:\-]\s*(.+)$", re.IGNORECASE),
    "department": re.compile(r"^\s*(?:department|team)\s*[:\-]\s*(.+)$", re.IGNORECASE),
    "employment_type": re.compile(r"^\s*(?:employment\s+type|job\s+type|type)\s*[:\-]\s*(.+)$", re.IGNORECASE),
    "required_experience": re.compile(r"^\s*(?:experience(?:\s+level)?|required\s+experience)\s*[:\-]\s*(.+)$", re.IGNORECASE),
    "required_education": re.compile(r"^\s*(?:education(?:\s+level)?|required\s+education)\s*[:\-]\s*(.+)$", re.IGNORECASE),
    "function": re.compile(r"^\s*(?:job\s+function|function)\s*[:\-]\s*(.+)$", re.IGNORECASE),
}

SALARY_TEXT_RE = re.compile(
    r"((?:[$£€]\s?[\d,]+(?:\.\d+)?\s*(?:k)?\s*(?:[-–to]+\s*[$£€]?\s?[\d,]+(?:\.\d+)?\s*(?:k)?)?))",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def _get_ocr_engine():
    """Lazily initialize RapidOCR once per process (if installed)."""
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def ocr_available() -> bool:
    """Return True if RapidOCR is importable."""
    try:
        import rapidocr_onnxruntime  # noqa: F401

        return True
    except Exception:
        return False


def extract_text_from_upload(file_bytes: bytes, filename: str) -> tuple[str, str]:
    """Extract plain text from TXT, MD, PDF, DOCX, or image (PNG/JPG/WEBP) bytes.

    Returns ``(extracted_text, extraction_method)``.
    """
    ext = (filename.rsplit(".", 1)[-1] if "." in filename else "").lower()

    if ext in ("txt", "md", "text", "log"):
        for enc in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                return file_bytes.decode(enc).strip(), f"Plain text ({ext.upper()})"
            except UnicodeDecodeError:
                continue
        return file_bytes.decode("utf-8", errors="replace").strip(), f"Plain text ({ext.upper()})"

    if ext == "pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(file_bytes))
        pages = [p.extract_text() or "" for p in reader.pages]
        text = "\n\n".join(p.strip() for p in pages if p.strip()).strip()
        if not text:
            raise ValueError(
                "This PDF appears to be scanned (no selectable text). Upload a screenshot PNG/JPG instead."
            )
        return text, f"PDF text extraction ({len(reader.pages)} page{'s' if len(reader.pages) != 1 else ''})"

    if ext == "docx":
        from docx import Document

        doc = Document(io.BytesIO(file_bytes))
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for tbl in doc.tables:
            for row in tbl.rows:
                row_txt = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
                if row_txt:
                    parts.append(row_txt)
        text = "\n".join(parts).strip()
        if not text:
            raise ValueError("No readable text was found inside this DOCX file.")
        return text, "DOCX text extraction"

    if ext in ("png", "jpg", "jpeg", "webp", "bmp"):
        import numpy as np
        from PIL import Image

        if not ocr_available():
            raise RuntimeError(
                "Image OCR dependency (rapidocr-onnxruntime) is not installed. "
                "Paste the text or upload a .txt / .pdf / .docx file instead."
            )
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        arr = np.asarray(img)
        engine = _get_ocr_engine()
        result, _ = engine(arr)
        if not result:
            raise ValueError("No text could be detected in this image. Try a clearer screenshot.")
        # Sort roughly top-to-bottom, left-to-right by bounding box
        lines = sorted(
            ((item[0][0][1], item[0][0][0], item[1]) for item in result if len(item) >= 2 and item[1].strip()),
            key=lambda t: (round(t[0] / 12) * 12, t[1]),
        )
        text = "\n".join(line[2].strip() for line in lines).strip()
        return text, f"Image OCR (RapidOCR, {len(lines)} lines detected)"

    raise ValueError(f"Unsupported file format '.{ext}'. Use TXT, PDF, DOCX, PNG, or JPG.")


def _infer_employment_type(text_lower: str) -> str:
    if re.search(r"\bpart[\s-]?time\b", text_lower):
        return "Part-time"
    if re.search(r"\bintern(?:ship)?\b", text_lower):
        return "Internship"
    if re.search(r"\bcontract(?:or)?\b", text_lower):
        return "Contract"
    if re.search(r"\btemporary\b|\btemp\s+role\b", text_lower):
        return "Temporary"
    if re.search(r"\bfull[\s-]?time\b", text_lower):
        return "Full-time"
    return ""


def _infer_experience(text_lower: str) -> str:
    if re.search(r"\bno\s+experience\b|\bentry[\s-]?level\b|\bfresher\b|\bgraduate\b", text_lower):
        return "Entry level"
    if re.search(r"\bdirector\b|\bvp\b|\bvice\s+president\b", text_lower):
        return "Director"
    if re.search(r"\bexecutive\b|\bchief\s+\w+\s+officer\b", text_lower):
        return "Executive"
    if re.search(r"\bmid[\s-]?senior\b|\bsenior\b|\b[5-9]\+\s*years\b|\b1\d\+\s*years\b", text_lower):
        return "Mid-Senior level"
    if re.search(r"\bassociate\b|\b[2-4]\+?\s*years\b", text_lower):
        return "Associate"
    if re.search(r"\binternship\b|\bintern\b", text_lower):
        return "Internship"
    return ""


def _infer_education(text_lower: str) -> str:
    if re.search(r"\bphd\b|\bdoctorate\b", text_lower):
        return "Doctorate"
    if re.search(r"\bmaster(?:'s|\s+degree)?\b|\bm\.?s\.?\b|\bmba\b", text_lower):
        return "Master's Degree"
    if re.search(r"\bbachelor(?:'s|\s+degree)?\b|\bb\.?s\.?\b|\bb\.?tech\b|\bb\.?e\.?\b|\bundergraduate\b", text_lower):
        return "Bachelor's Degree"
    if re.search(r"\bassociate\s+degree\b", text_lower):
        return "Associate Degree"
    if re.search(r"\bhigh\s+school\b|\bdiploma\b|\b12th\b", text_lower):
        return "High School or equivalent"
    return ""


def _infer_telecommuting(text_lower: str) -> int:
    return int(
        bool(
            re.search(
                r"\b(remote|work\s+from\s+home|wfh|telecommut\w*|fully\s+remote|work\s+remotely|home[\s-]based)\b",
                text_lower,
            )
        )
    )


def _match_inline_section(line: str) -> tuple[str, str] | None:
    """Detect inline section headers like 'Requirements: Bachelor degree...'."""
    for field, pat in (
        ("company_profile", re.compile(r"^\s*(?:about\s+(?:us|the\s+company)|company\s+profile)\s*[:\-]\s*(.+)$", re.IGNORECASE)),
        ("description", re.compile(r"^\s*(?:job\s+description|description|overview|responsibilities)\s*[:\-]\s*(.+)$", re.IGNORECASE)),
        ("requirements", re.compile(r"^\s*(?:requirements|qualifications|skills)\s*[:\-]\s*(.+)$", re.IGNORECASE)),
        ("benefits", re.compile(r"^\s*(?:benefits|perks|what\s+we\s+offer)\s*[:\-]\s*(.+)$", re.IGNORECASE)),
    ):
        m = pat.match(line)
        if m:
            return field, m.group(1).strip()
    return None


def parse_raw_job_posting(raw_text: str) -> tuple[dict[str, Any], list[str]]:
    """Parse a raw pasted/OCR'd job posting into structured EMSCAD-compatible fields.

    Returns ``(posting_dict, detected_notes)``.
    """
    posting: dict[str, Any] = {
        "title": "",
        "location": "",
        "department": "",
        "salary_range": "",
        "company_profile": "",
        "description": "",
        "requirements": "",
        "benefits": "",
        "telecommuting": 0,
        "has_company_logo": 0,
        "has_questions": 0,
        "employment_type": "",
        "required_experience": "",
        "required_education": "",
        "industry": "",
        "function": "",
    }
    notes: list[str] = []

    text = (raw_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return posting, notes

    lines = [ln.strip() for ln in text.split("\n")]
    section_buffers: dict[str, list[str]] = {
        "company_profile": [],
        "description": [],
        "requirements": [],
        "benefits": [],
    }
    current_section = "description"
    title_assigned = False

    for line in lines:
        if not line:
            continue

        # 1. Explicit inline metadata label (e.g. "Location: US, CA, San Francisco")
        matched_meta = False
        for field, pat in INLINE_LABEL_PATTERNS.items():
            m = pat.match(line)
            if m:
                val = m.group(1).strip()
                if val and not posting[field]:
                    posting[field] = val
                    if field == "title":
                        title_assigned = True
                    matched_meta = True
                    break
        if matched_meta:
            continue

        # 2. Explicit inline section label (e.g. "Requirements: 2+ years Python...")
        inline_sec = _match_inline_section(line)
        if inline_sec is not None:
            sec_name, rest = inline_sec
            current_section = sec_name
            section_buffers[sec_name].append(rest)
            continue

        # 3. Standalone section heading (e.g. "Requirements", "Benefits:")
        matched_heading = False
        for sec_name, pat in SECTION_PATTERNS:
            if pat.match(line):
                current_section = sec_name
                matched_heading = True
                break
        if matched_heading:
            continue

        # 4. First short standalone line becomes the title if no explicit "Title:" label existed
        if not title_assigned and len(line) <= 110:
            posting["title"] = line
            title_assigned = True
            continue

        section_buffers[current_section].append(line)

    for sec_name, buf in section_buffers.items():
        posting[sec_name] = "\n".join(buf).strip()

    # Fallback: if everything landed in title (tiny 1-line ad), mirror it to description
    if posting["title"] and not any(
        posting[c] for c in ("company_profile", "description", "requirements", "benefits")
    ):
        posting["description"] = posting["title"]

    text_lower = text.lower()

    # Heuristic metadata inference when not explicitly labeled
    if not posting["employment_type"]:
        posting["employment_type"] = _infer_employment_type(text_lower)
    if not posting["required_experience"]:
        posting["required_experience"] = _infer_experience(text_lower)
    if not posting["required_education"]:
        posting["required_education"] = _infer_education(text_lower)
    posting["telecommuting"] = _infer_telecommuting(text_lower)

    if not posting["salary_range"]:
        sm = SALARY_TEXT_RE.search(text)
        if sm:
            posting["salary_range"] = sm.group(1).strip()

    # Build human-readable summary notes of what was auto-detected
    if posting["title"]:
        notes.append(f"Title: **{posting['title'][:60]}**")
    detected_sections = [
        lbl
        for key, lbl in [
            ("company_profile", "Company Profile"),
            ("description", "Description"),
            ("requirements", "Requirements"),
            ("benefits", "Benefits"),
        ]
        if posting[key]
    ]
    if detected_sections:
        notes.append("Sections: " + ", ".join(detected_sections))
    meta_bits = []
    if posting["location"]:
        meta_bits.append(f"location={posting['location']}")
    if posting["salary_range"]:
        meta_bits.append(f"salary={posting['salary_range']}")
    if posting["employment_type"]:
        meta_bits.append(posting["employment_type"])
    if posting["required_experience"]:
        meta_bits.append(posting["required_experience"])
    if posting["required_education"]:
        meta_bits.append(posting["required_education"])
    if posting["telecommuting"]:
        meta_bits.append("Remote")
    if meta_bits:
        notes.append("Auto-detected: " + " | ".join(meta_bits))

    return posting, notes
