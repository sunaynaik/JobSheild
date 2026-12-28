"""Extract text from uploaded job postings (TXT, PDF, DOCX, PNG/JPG) and auto-parse fields."""

from __future__ import annotations

import io
import re
from functools import lru_cache
from typing import Any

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
            r"^\s*(?:requirements|qualifications?(?:\s+and\s+skills)?|skills(?:\s+and\s+experience)?|what\s+we(?:'re|\s+are)\s+looking\s+for|must\s+have|eligibility|who\s+you\s+are|education(?:\s+and\s+experience)?)\s*:?\s*$",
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
    r"((?:[$£€]\s?[\d,]+(?:\.\d+)?\s*k?(?:\s*[-–to]+\s*[$£€]?\s?[\d,]+(?:\.\d+)?\s*k?)?)"
    r"|(?:\b\d[\d,]*(?:\.\d+)?\s*[-–to]+\s*\d[\d,]*(?:\.\d+)?\s*(?:usd|cad|eur|gbp|inr|aud)\s*(?:per\s+(?:day|hour|week|month|year)|/\s*(?:day|hr|wk|mo))?))",
    re.IGNORECASE,
)

# Phone/SMS UI chrome and generic banner lines to skip when selecting the job title.
NON_TITLE_LINE_RE = re.compile(
    r"^(?:"
    r"[\+\d\s\(\)\-\.]{7,}|"  # standalone phone numbers
    r"(?:text\s*message|sms|imessage|whatsapp|telegram)[\s\-•·]*(?:sms)?|"
    r"(?:yesterday|today|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b.*|"
    r"report\s*spam|"
    r"if\s+you\s+did\s+not\s+expect.*|"
    r"(?:we\s*are\s*)?hiring[!.]*|"
    r"we\s*are|"
    r"ire|"
    r"join\s+our\s+(?:professional\s+)?team[!.]*|"
    r"apply\s+now[!.]*|"
    r"scan\s+the\s+qr.*|"
    r"salary\s*:.*|"
    r"working\s+hours?\s*:.*"
    r")$",
    re.IGNORECASE,
)

PURE_ALPHA_RE = re.compile(r"^[A-Za-z]{6,}$")
PUNCT_SPACE_RE = re.compile(r"([,;:])(?=[A-Za-z0-9\"])")
DIGIT_ALPHA_RE = re.compile(r"(\d)([A-Za-z]{2,})")
ALPHA_DIGIT_RE = re.compile(r"([A-Za-z]{2,})(\d)")
CAMEL_SPLIT_RE = re.compile(r"([a-z])([A-Z])")
TOKEN_SPLIT_RE = re.compile(r"(\s+|[^\w@#.\-/+]+)")
SKIP_TOKEN_RE = re.compile(r"(?:https?://|www\.|@|#[A-Z]+_[a-f0-9]+#)", re.IGNORECASE)


@lru_cache(maxsize=1)
def _get_ocr_engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


@lru_cache(maxsize=1)
def _get_word_splitter():
    try:
        import wordninja

        vocab = set(wordninja.DEFAULT_LANGUAGE_MODEL._wordcost.keys())
        return wordninja, vocab
    except Exception:
        return None, set()


def ocr_available() -> bool:
    try:
        import rapidocr_onnxruntime  # noqa: F401

        return True
    except Exception:
        return False


def _restore_ocr_spaces(line: str) -> str:
    """Restore missing spaces in glued OCR lines while leaving real words and URLs intact."""
    wordninja, vocab = _get_word_splitter()
    if wordninja is None:
        return line

    # Check whether this line looks OCR-glued (very few spaces or CamelCase joins)
    alpha_len = sum(ch.isalpha() for ch in line)
    space_cnt = line.count(" ")
    looks_glued_line = alpha_len >= 12 and (space_cnt == 0 or space_cnt / max(1, len(line)) < 0.08)

    # First gently insert spaces after punctuation and digit/word boundaries (except URLs/emails/ordinals like 12th)
    def _clean_piece(tok: str) -> str:
        if not tok or tok.isspace() or SKIP_TOKEN_RE.search(tok):
            return tok
        # Preserve ordinals like 12th, 1st, 2nd, 3rd
        if re.fullmatch(r"\d+(?:st|nd|rd|th)", tok, re.IGNORECASE):
            return tok
        # Fix common OCR l->I mistake at start of word (e.g., "lnterested" -> "Interested")
        if re.match(r"^l[a-z]{5,}", tok) and tok.lower() not in vocab:
            cand = "I" + tok[1:]
            if cand.lower() in vocab:
                tok = cand
        # Handle glued number+letters like "100-500CADperday" or "12thPass"
        if any(ch.isdigit() for ch in tok) and any(ch.isalpha() for ch in tok):
            # Split around digit chunks carefully, preserving 12th/1st/2nd/3rd
            parts = re.findall(r"\d+(?:st|nd|rd|th)?|[A-Za-z]+|[^A-Za-z\d]+", tok)
            rebuilt = []
            for p in parts:
                if PURE_ALPHA_RE.match(p) and p.lower() not in vocab:
                    rebuilt.append(" ".join(wordninja.split(p)))
                else:
                    rebuilt.append(p)
            joined = " ".join(rebuilt)
            joined = re.sub(r"\s*-\s*", "-", joined)
            joined = re.sub(r"\s*:\s*", ": ", joined)
            return joined

        # Pure alphabetic tokens: split only CamelCase joins or long unknown glued strings (>= 11 chars)
        if PURE_ALPHA_RE.match(tok):
            low = tok.lower()
            has_camel = bool(CAMEL_SPLIT_RE.search(tok))
            if has_camel and (looks_glued_line or len(tok) >= 8):
                split_parts = wordninja.split(tok)
                if len(split_parts) > 1 and not all(len(p) == 1 for p in split_parts):
                    return " ".join(split_parts)
            elif low not in vocab and len(tok) >= 11:
                split_parts = wordninja.split(tok)
                if len(split_parts) > 1 and not all(len(p) == 1 for p in split_parts):
                    return " ".join(split_parts)
        return tok

    # Preserve email/URL/phone tokens whole before spacing punctuation and quotes
    if not SKIP_TOKEN_RE.search(line):
        protected = PUNCT_SPACE_RE.sub(r"\1 ", line)
        protected = re.sub(r'([A-Za-z])"([A-Za-z])', r'\1 "\2', protected)
        protected = re.sub(r'([A-Za-z])"([A-Za-z])', r'\1" \2', protected)
    else:
        protected = line
    tokens = TOKEN_SPLIT_RE.split(protected)
    out = "".join(_clean_piece(t) for t in tokens)
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    return out


def _preprocess_image_for_ocr(img_rgb):
    """Upscale smaller screenshots gently for sharper OCR word boundaries."""
    import cv2

    h, w = img_rgb.shape[:2]
    longest = max(h, w)
    if longest < 1100:
        scale = min(2.0, 1280.0 / max(1, longest))
        img_rgb = cv2.resize(img_rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return img_rgb


def extract_text_from_upload(file_bytes: bytes, filename: str) -> tuple[str, str]:
    """Extract plain text from TXT, MD, PDF, DOCX, or image (PNG/JPG/WEBP) bytes."""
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
        arr = _preprocess_image_for_ocr(np.asarray(img))
        engine = _get_ocr_engine()
        result, _ = engine(arr)
        if not result:
            raise ValueError("No text could be detected in this image. Try a clearer screenshot.")
        lines_raw = sorted(
            ((item[0][0][1], item[0][0][0], item[1]) for item in result if len(item) >= 2 and item[1].strip()),
            key=lambda t: (round(t[0] / 12) * 12, t[1]),
        )
        cleaned_lines = [_restore_ocr_spaces(ln[2].strip()) for ln in lines_raw]
        text = "\n".join(ln for ln in cleaned_lines if ln).strip()
        return text, f"Image OCR (RapidOCR + word-spacing cleanup, {len(cleaned_lines)} lines)"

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
                r"\b(remote|work\s+from\s+home|wfh|telecommut\w*|fully\s+remote|work\s+remotely|home[\s-]based|done\s+at\s+home)\b",
                text_lower,
            )
        )
    )


def _match_inline_section(line: str) -> tuple[str, str] | None:
    for field, pat in (
        ("company_profile", re.compile(r"^\s*(?:about\s+(?:us|the\s+company)|company\s+profile)\s*[:\-]\s*(.+)$", re.IGNORECASE)),
        ("description", re.compile(r"^\s*(?:job\s+description|description|overview|responsibilities)\s*[:\-]\s*(.+)$", re.IGNORECASE)),
        ("requirements", re.compile(r"^\s*(?:requirements|qualifications?|skills|eligibility)\s*[:\-]\s*(.+)$", re.IGNORECASE)),
        ("benefits", re.compile(r"^\s*(?:benefits|perks|what\s+we\s+offer)\s*[:\-]\s*(.+)$", re.IGNORECASE)),
    ):
        m = pat.match(line)
        if m:
            return field, m.group(1).strip()
    return None


def parse_raw_job_posting(raw_text: str) -> tuple[dict[str, Any], list[str]]:
    """Parse a raw pasted/OCR'd job posting into EMSCAD-compatible fields."""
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

        inline_sec = _match_inline_section(line)
        if inline_sec is not None:
            sec_name, rest = inline_sec
            current_section = sec_name
            section_buffers[sec_name].append(rest)
            continue

        matched_heading = False
        for sec_name, pat in SECTION_PATTERNS:
            if pat.match(line):
                current_section = sec_name
                matched_heading = True
                break
        if matched_heading:
            continue

        # Skip phone numbers, SMS UI chrome, and generic "WE ARE HIRING" banners for the title
        if not title_assigned and 3 <= len(line) <= 110 and not NON_TITLE_LINE_RE.match(line):
            posting["title"] = line
            title_assigned = True
            continue

        section_buffers[current_section].append(line)

    for sec_name, buf in section_buffers.items():
        posting[sec_name] = "\n".join(buf).strip()

    if posting["title"] and not any(
        posting[c] for c in ("company_profile", "description", "requirements", "benefits")
    ):
        posting["description"] = posting["title"]

    text_lower = text.lower()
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


def has_portal_metadata(posting: dict[str, Any], raw_text: str = "") -> bool:
    """Estimate whether portal-level metadata is actually observed (vs missing from a photo/flyer)."""
    word_count = len((raw_text or " ".join(str(posting.get(c, "")) for c in ("title", "company_profile", "description", "requirements", "benefits"))).split())
    has_structured = bool(
        posting.get("has_company_logo")
        or posting.get("has_questions")
        or str(posting.get("company_profile", "")).strip()
        or str(posting.get("industry", "")).strip()
        or str(posting.get("function", "")).strip()
        or str(posting.get("department", "")).strip()
        or str(posting.get("location", "")).strip()
    )
    return has_structured and word_count >= 55
