"""extractor.py — Unified multi-modal content extraction.

Handles PDF, DOCX, TXT, and Images (Vision + OCR). 
Extracts semantic text used for enrichment and embedding.
"""

from __future__ import annotations

import base64
import io
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Iterable

import docx
from PIL import Image

try:  # PyMuPDF gives us much better PDF text + page rendering than pypdf
    import fitz  # type: ignore
    _HAS_PYMUPDF = True
except Exception:
    _HAS_PYMUPDF = False
    from pypdf import PdfReader

from vectorstore import VectorStore, get_default_store, hash_file_quick

# ── OCR Engine (Lazy Init) ───────────────────────────────────────

_OCR_ENGINE = None
_OCR_LOCK = threading.Lock()

def _get_ocr_engine():
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        with _OCR_LOCK:
            if _OCR_ENGINE is None:
                try:
                    import embedding
                    from rapidocr_onnxruntime import RapidOCR # type: ignore
                    # RapidOCR automatically detects GPU if onnxruntime-gpu is installed
                    _OCR_ENGINE = RapidOCR()
                    print("[OCR] RapidOCR initialized (ONNX Runtime Backend)")
                except Exception as e:
                    print(f"[OCR] Failed to init RapidOCR: {e}")
                    return None
    return _OCR_ENGINE

# ── Constants ────────────────────────────────────────────────────

EXTRACT_MAX_CHARS = 1000000 # Supporting up to 1 million characters (approx 500 pages)
PDF_MAX_PAGES = 1000      # Supporting up to 1000 pages for large documents
PDF_MIN_TEXT_FOR_OCR = 80  # if extracted text < this, try OCR

TEXT_EXTS  = {
    ".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".json", ".jsonl", ".log",
    ".xml", ".yaml", ".yml", ".toml", ".ini", ".cfg",
    ".py", ".pyw", ".js", ".jsx", ".ts", ".tsx", ".html", ".htm", ".css", ".scss",
    ".java", ".kt", ".c", ".h", ".cpp", ".cc", ".hpp", ".cs", ".go", ".rs",
    ".rb", ".php", ".swift", ".m", ".lua", ".sh", ".bat", ".ps1", ".sql",
}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff"}
DOC_PDF    = {".pdf"}
DOC_DOCX   = {".docx"}
ARCHIVE_EXTS = {".zip", ".tar", ".gz", ".7z", ".rar", ".jar"}
EXEC_EXTS    = {".exe", ".msi", ".dll", ".sys", ".bat", ".cmd"}

# ── OCR (Disabled) ───────────────────────────────────────────────

def _ocr_image_bytes(data: bytes) -> str:
    """Extract text from image bytes using RapidOCR (ONNX)."""
    engine = _get_ocr_engine()
    if not engine:
        return ""
    
    try:
        import numpy as np
        img = Image.open(io.BytesIO(data)).convert("RGB")
        img_np = np.array(img)
        
        # RapidOCR returns (result, elapse)
        # result is a list of [ [box], text, score ]
        results, _ = engine(img_np)
        if not results:
            return ""
            
        lines = []
        for res in results:
            text = res[1]
            score = float(res[2])
            if score > 0.4: # Keep reasonably confident results
                lines.append(text)
        
        return " ".join(lines).strip()
    except Exception as e:
        print(f"[OCR] Extraction error: {e}")
        return ""


# ── Per-format extractors ────────────────────────────────────────

def _read_text(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read(EXTRACT_MAX_CHARS)
    except OSError:
        return ""


def _read_pdf(path: str) -> str:
    text = ""
    # Strategy 1: Try PyMuPDF (Best quality)
    if _HAS_PYMUPDF:
        try:
            with fitz.open(path) as doc:
                pages = []
                for i, page in enumerate(doc):
                    if i >= PDF_MAX_PAGES: break
                    pages.append(f"[Page {i+1}]\n" + (page.get_text("text") or ""))
                text = "\n".join(pages).strip()
        except Exception as e:
            print(f"[PDF] PyMuPDF error on {os.path.basename(path)}: {e}")
            text = ""

    # Strategy 2: Fallback to pypdf if text is still empty or PyMuPDF failed
    if not text.strip():
        try:
            from pypdf import PdfReader
            reader = PdfReader(path)
            pages = []
            for i, page in enumerate(reader.pages):
                if i >= PDF_MAX_PAGES: break
                pages.append(f"[Page {i+1}]\n" + (page.extract_text() or ""))
            text = "\n".join(pages).strip()
            if text:
                print(f"[PDF] pypdf fallback successful for {os.path.basename(path)}")
        except Exception as e:
            print(f"[PDF] pypdf error on {os.path.basename(path)}: {e}")

    # Strategy 3: If still very little text, try OCR on the FIRST page only
    if len(text) < PDF_MIN_TEXT_FOR_OCR and _HAS_PYMUPDF:
        try:
            with fitz.open(path) as doc:
                if len(doc) > 0:
                    pix = doc[0].get_pixmap(dpi=150)
                    ocr_text = _ocr_image_bytes(pix.tobytes("png"))
                    if ocr_text:
                        text = (text + "\n" + ocr_text).strip()
        except:
            pass

    return text[:EXTRACT_MAX_CHARS]


def _read_docx(path: str) -> str:
    try:
        doc = docx.Document(path)
        parts = [p.text for p in doc.paragraphs if p.text]
        # Tables often carry the most discriminating signal in invoices/forms.
        for tbl in getattr(doc, "tables", []):
            for row in tbl.rows:
                # Join cells with ' | ' to preserve the tabular relationship between columns
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
        return "\n".join(parts)[:EXTRACT_MAX_CHARS]
    except Exception:
        return ""


def _image_to_b64(path: str, max_side: int = 768) -> str | None:
    """Encode an image as a JPEG base64 payload, downsizing aggressively."""
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            img.thumbnail((max_side, max_side))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=82)
            return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return None


# ── Vision describe via local Gemma (rich, multi-aspect) ─────────

# Shorter prompt — Gemma 2B-IQ4 is happier with concise instructions and the
# longer version was occasionally returning empty completions on screenshots.
VISION_PROMPT = (
    "Describe this image concretely in 3-5 sentences for indexing. "
    "Name the main subject specifically (e.g. 'orange tabby cat', "
    "'Toyota SUV', 'tractor in field', 'mediterranean salad'). "
    "Mention scene type (photo/screenshot/document), domain "
    "(animal/vehicle/food/plant/tech/etc.), notable colors, and any visible "
    "text. Use specific nouns. Do NOT start with 'this image shows'. "
    "Also include key associated concepts, synonyms, categories, and actions "
    "(e.g., for a bird, mention 'bird', 'animal', 'fly', 'wings', 'feather', 'nature') "
    "to help with future search queries."
)


def _describe_image(
    path: str,
    llm_call: Callable[[list[dict], int], str] | None,
) -> str:
    """Build a discriminative caption: vision LLM + OCR text + visual signature."""
    parts: list[str] = []
    fname = os.path.basename(path)
    b64 = _image_to_b64(path)
    vision_chars = 0
    ocr_chars = 0

    if b64 and llm_call is not None:
        try:
            cap = llm_call(
                [{"role": "user", "content": [
                    {"type": "text", "text": VISION_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ]}],
                256,
            )
            if cap:
                cap = cap.strip()
                vision_chars = len(cap)
                parts.append(cap)
        except Exception as e:
            print(f"[IMG] {fname}: vision LLM exception: {e}")

    # OCR — surfaces UI text, slide titles, brand names that vision misses.
    try:
        with open(path, "rb") as f:
            ocr = _ocr_image_bytes(f.read())
            if ocr:
                ocr = ocr[:1000] # Limit OCR text to prevent LLM context overflow
        if ocr:
            ocr_chars = len(ocr)
            parts.append(f"On-image text: {ocr}")
    except OSError as e:
        print(f"[IMG] {fname}: OCR open failed: {e}")

    # Visual signature: even when vision and OCR both fail, we want every image
    # to land at a *different* point in embedding space. Color/aspect words
    # are crude but they're far better than identical fallback strings.
    sig = _visual_signature(path)
    if sig:
        parts.append(f"Visual: {sig}")

    print(
        f"[IMG] {fname}: vision={vision_chars}c, ocr={ocr_chars}c, "
        f"sig={'yes' if sig else 'no'}"
    )
    return " ".join(parts).strip()


def _visual_signature(path: str) -> str:
    """Return a short, *file-discriminative* word soup describing pixels.

    Used as a fallback so two visually different screenshots embed differently
    even when the local vision LLM and OCR both come back empty.
    """
    try:
        import numpy as np
        with Image.open(path) as img:
            img = img.convert("RGB")
            w, h = img.size
            # Aspect descriptor.
            if w > h * 1.2:
                aspect = "wide"
            elif h > w * 1.2:
                aspect = "tall"
            else:
                aspect = "square"
            # Down-sample to keep this cheap.
            small = img.resize((24, 24))
            arr = np.asarray(small, dtype=np.float32) / 255.0
            r, g, b = arr[..., 0].mean(), arr[..., 1].mean(), arr[..., 2].mean()
            # Lab-ish hue tags — coarse but stable across the image set.
            hue_words: list[str] = []
            if r > g + 0.05 and r > b + 0.05: hue_words.append("reddish")
            if g > r + 0.05 and g > b + 0.05: hue_words.append("greenish")
            if b > r + 0.05 and b > g + 0.05: hue_words.append("bluish")
            brightness = float((r + g + b) / 3.0)
            if brightness > 0.78:   tone = "bright"
            elif brightness > 0.55: tone = "light"
            elif brightness > 0.30: tone = "medium"
            else:                   tone = "dark"
            saturation = float(arr.std())
            sat_word = "vivid" if saturation > 0.22 else "muted"
            # Quantize the dominant per-channel mean to bucket integers — this
            # gives every image a unique-looking trailing signature even when
            # the words above happen to match another file.
            sig_id = (
                f"r{int(r * 255):03d}g{int(g * 255):03d}b{int(b * 255):03d}"
                f"_{aspect}_{tone}_{sat_word}"
            )
            words = " ".join(hue_words) if hue_words else "neutral"
            return f"{aspect} {tone} {sat_word} {words} ({sig_id})"
    except Exception:
        return ""


# ── Public API ───────────────────────────────────────────────────

def _classify(ext: str) -> str:
    if ext in IMAGE_EXTS:    return "image"
    if ext in DOC_PDF:       return "pdf"
    if ext in DOC_DOCX:      return "docx"
    if ext in TEXT_EXTS:     return "text"
    if ext in ARCHIVE_EXTS:  return "archive"
    if ext in EXEC_EXTS:     return "executable"
    return "binary"


# ── Generic filename detection ───────────────────────────────────

# Patterns where the filename is *only* a timestamp / counter / generic word.
# When we hit one we strip the filename so it cannot dominate the embedding.
_GENERIC_NAME_PATTERNS = [
    re.compile(r"^ekran\s*g[öo]r[üu]nt[üu]s[üu]\b", re.IGNORECASE),
    re.compile(r"^screen\s*shot\b", re.IGNORECASE),
    re.compile(r"^screenshot\b", re.IGNORECASE),
    re.compile(r"^img[\s_-]*\d+$", re.IGNORECASE),
    re.compile(r"^image[\s_-]*\d+$", re.IGNORECASE),
    re.compile(r"^dsc[\s_-]*\d+$", re.IGNORECASE),
    re.compile(r"^p\d+$", re.IGNORECASE),                # P1080001
    re.compile(r"^scan[\s_-]*\d+$", re.IGNORECASE),
    re.compile(r"^camscanner\b", re.IGNORECASE),
    re.compile(r"^untitled\b", re.IGNORECASE),
    re.compile(r"^new\s+(document|file|image)\b", re.IGNORECASE),
    re.compile(r"^document\d*$", re.IGNORECASE),
    re.compile(r"^copy(\s+of)?\b", re.IGNORECASE),
    re.compile(r"^[\d\s\-_:.]+$"),                       # date/time/number only
    re.compile(r"^[a-f0-9]{12,}$", re.IGNORECASE),       # hash-like
    re.compile(r"^[0-9a-f-]{32,}$", re.IGNORECASE),      # uuid-like
]


def _is_generic_filename(name_no_ext: str) -> bool:
    s = name_no_ext.strip()
    if not s:
        return True
    # If the bulk of the name is digits/separators with little alpha content,
    # treat as generic (e.g. "1.5.2709", "202110030921", "151514").
    digits = sum(c.isdigit() for c in s)
    alpha = sum(c.isalpha() for c in s)
    if alpha == 0:
        return True
    if digits >= alpha * 2 and alpha < 6:
        return True
    for pat in _GENERIC_NAME_PATTERNS:
        if pat.match(s):
            return True
    return False


def _humanize_filename(name_no_ext: str) -> str:
    """Make filenames readable for the embedder ('toyota_c-hr' → 'toyota c hr')."""
    s = re.sub(r"[_\-\.]+", " ", name_no_ext)
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)  # camelCase → camel Case
    return re.sub(r"\s+", " ", s).strip()



def extract_one(
    path: str,
    *,
    llm_call: Callable[[list[dict], int], str] | None = None,
    store: VectorStore | None = None,
    job_id: str | None = None,
) -> tuple[str, str]:
    """Return (extracted_text, extract_kind) for *path*, hitting the cache.

    `llm_call` is only invoked for image captions and may be None to skip them
    (in which case images fall back to OCR + filename only).
    """
    from aitools import is_job_cancelled
    if is_job_cancelled(job_id):
        return "", "cancelled"

    store = store or get_default_store()
    try:
        st = os.stat(path)
    except OSError:
        return "", "missing"
    chash = hash_file_quick(path, st.st_size, st.st_mtime)

    cached = store.get_extracted_only(path, chash)
    if cached is not None and cached.get("extracted") is not None:
        # Cache hit — skip OCR/PDF-Read entirely
        return cached["extracted"], cached["extract_kind"]

    print(f"[EXTRACT] Re-reading file content: {os.path.basename(path)} ...")

    ext = os.path.splitext(path)[1].lower()
    kind = _classify(ext)

    if kind == "image":
        text = _describe_image(path, llm_call)
    elif kind == "pdf":
        text = _read_pdf(path)
    elif kind == "docx":
        text = _read_docx(path)
    elif kind == "text":
        text = _read_text(path)
    else:
        # archives / executables / unknown binaries: filename-only signal.
        text = ""

    text = (text or "").strip()

    # Last-resort discriminator: if extraction came back empty, append a stable
    # but file-unique tag so different files never share an identical embedding
    # text and collapse into a single cluster with confidence=1.0.
    if not text:
        unique_tag = f"size{st.st_size}_mtime{int(st.st_mtime)}"
        text = f"[{kind}] {os.path.basename(path)} ({unique_tag})"

    store.upsert_file(
        path=path,
        content_hash=chash,
        size=st.st_size,
        mtime=st.st_mtime,
        extracted=text,
        extract_kind=kind,
    )
    return text, kind


def extract_many(
    paths: Iterable[str],
    *,
    llm_call: Callable[[list[dict], int], str] | None = None,
    store: VectorStore | None = None,
    max_workers: int = 6,
    on_progress: Callable[[int, int], None] | None = None,
    job_id: str | None = None,
) -> dict[str, tuple[str, str]]:
    """Parallel extraction. Returns {path: (text, kind)}.
    """
    from aitools import is_job_cancelled
    paths = list(paths)
    images = [p for p in paths if os.path.splitext(p)[1].lower() in IMAGE_EXTS]
    others = [p for p in paths if os.path.splitext(p)[1].lower() not in IMAGE_EXTS]

    results: dict[str, tuple[str, str]] = {}
    done = 0
    total = len(paths)

    def _bump():
        nonlocal done
        done += 1
        if on_progress:
            try:
                on_progress(done, total)
            except Exception:
                pass

    # Non-image files: parallel I/O.
    if others:
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="extract") as ex:
            fut_to_path = {
                ex.submit(extract_one, p, llm_call=None, store=store, job_id=job_id): p for p in others
            }
            for fut in as_completed(fut_to_path):
                if is_job_cancelled(job_id):
                    for f in fut_to_path:
                        f.cancel()
                    break
                p = fut_to_path[fut]
                try:
                    results[p] = fut.result()
                    # print(f"[Extract] Done: {os.path.basename(p)}")
                except Exception as e:
                    print(f"[Extract] Error on {os.path.basename(p)}: {e}")
                    results[p] = ("", "error")
                _bump()

    # Image files: parallel (thanks to -np 4 slots).
    if images:
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="extract-img") as ex:
            fut_to_path = {
                ex.submit(extract_one, p, llm_call=llm_call, store=store, job_id=job_id): p for p in images
            }
            for fut in as_completed(fut_to_path):
                if is_job_cancelled(job_id):
                    for f in fut_to_path:
                        f.cancel()
                    break
                p = fut_to_path[fut]
                try:
                    print(f"[Extract] Done image: {os.path.basename(p)}")
                    results[p] = fut.result()
                except Exception as e:
                    print(f"[Extract] Image error {os.path.basename(p)}: {e}")
                    results[p] = ("", "error")
                _bump()

    return results
