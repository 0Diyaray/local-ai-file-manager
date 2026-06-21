"""enrich.py — Per-file LLM-driven structured metadata extraction.

Captures title, domain, topics, and summary for each file. 
Results are cached in the vector store to minimize LLM usage.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Callable

from vectorstore import VectorStore, get_default_store, hash_file_quick

# ── Domain enum ──────────────────────────────────────────────────

# Kept deliberately small (14 buckets) and stable: the LLM is asked to pick
# one, and the dominant value across a cluster becomes the folder name.
DOMAIN_ENUM = (
    "animal", "vehicle", "food", "plant",
    "technology", "finance", "legal", "medical",
    "academic", "research", "entertainment", "personal",
    "business", "other",
)

DOMAIN_LABEL = {
    "animal":        "Animals",
    "vehicle":       "Vehicles",
    "food":          "Food",
    "plant":         "Plants",
    "technology":    "Technology",
    "finance":       "Finance",
    "legal":         "Legal",
    "medical":       "Medical",
    "academic":      "Academic",
    "research":      "Research",
    "entertainment": "Entertainment",
    "personal":      "Personal",
    "business":      "Business",
    "other":         "Other",
}

# ── JSON schema (used both as prompt scaffold and validator) ─────

METADATA_FIELDS = ("title", "domain", "topics", "summary", "language", "key_entities")
MAX_TOPICS = 5
MAX_KEY_ENTITIES = 6


def _enrich_system_prompt() -> str:
    return (
        "Act as a professional file organizer. Extract metadata into a compact JSON object with EXACTLY these fields:\n"
        "  title, domain (one of: " + ", ".join(DOMAIN_ENUM) + "), topics (array), "
        "summary, language, key_entities (array).\n"
        "If the content snippet is empty or poor, use the FILENAME to infer a professional summary and title. "
        "Do NOT return generic messages like 'no content extracted'. Be helpful and descriptive.\n"
        "Output JSON ONLY."
    )


def _build_user_prompt(filename: str, kind: str, content_snippet: str) -> str:
    snippet = (content_snippet or "").strip()
    if len(snippet) > 2400:
        snippet = snippet[:2400] + " ..."
    parts = [
        f"Filename: {filename}",
        f"Kind: {kind}",
    ]
    if snippet:
        parts.append("Content snippet:\n" + snippet)
    else:
        parts.append("Content snippet: (no readable content extracted)")
    parts.append("\nOutput JSON object:")
    return "\n\n".join(parts)


# ── Lenient JSON parsing ─────────────────────────────────────────

def _extract_first_json_object(raw: str) -> dict | None:
    text = raw.strip()
    if not text:
        return None
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            text = m.group(0)
    try:
        obj = json.loads(text)
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def _coerce_topics(value) -> list[str]:
    if isinstance(value, list):
        out: list[str] = []
        for v in value:
            if isinstance(v, str):
                v2 = v.strip()
                if v2:
                    out.append(v2)
        return out[:MAX_TOPICS]
    if isinstance(value, str):
        return [s.strip() for s in re.split(r"[,;]", value) if s.strip()][:MAX_TOPICS]
    return []


def _validate_metadata(obj: dict) -> dict:
    """Make every field present and well-typed; clamp lengths; lowercase domain."""
    title = str(obj.get("title", "")).strip()
    if len(title) > 80:
        title = title[:80].rstrip()

    domain_raw = str(obj.get("domain", "")).strip().lower()
    # Tolerate plurals / synonyms.
    domain_aliases = {
        "animals": "animal", "pets": "animal",
        "vehicles": "vehicle", "cars": "vehicle", "transport": "vehicle",
        "foods": "food", "recipe": "food", "recipes": "food", "cooking": "food",
        "plants": "plant", "nature": "plant",
        "tech": "technology", "computing": "technology", "software": "technology",
        "money": "finance", "tax": "finance", "taxes": "finance", "accounting": "finance",
        "law": "legal", "contract": "legal",
        "health": "medical", "medicine": "medical",
        "education": "academic", "school": "academic", "studies": "academic",
        "papers": "research", "article": "research", "articles": "research",
        "media": "entertainment", "music": "entertainment", "movies": "entertainment",
        "people": "personal", "self": "personal", "private": "personal",
        "work": "business", "office": "business", "report": "business",
    }
    domain = domain_aliases.get(domain_raw, domain_raw)
    if domain not in DOMAIN_ENUM:
        domain = "other"

    topics = _coerce_topics(obj.get("topics"))
    if not topics:
        topics = []

    summary = str(obj.get("summary", "")).strip()
    if len(summary) > 240:
        summary = summary[:240].rstrip()

    language = str(obj.get("language", "")).strip().lower() or "unknown"
    if len(language) > 24:
        language = language[:24]

    key_entities_raw = obj.get("key_entities", [])
    key_entities: list[str] = []
    if isinstance(key_entities_raw, list):
        for v in key_entities_raw:
            if isinstance(v, str) and v.strip():
                key_entities.append(v.strip()[:60])
    key_entities = key_entities[:MAX_KEY_ENTITIES]

    return {
        "title":        title or "Untitled",
        "domain":       domain,
        "topics":       topics,
        "summary":      summary,
        "language":     language,
        "key_entities": key_entities,
    }


def _model_signature(model_id: str) -> str:
    """Stable tag we embed in the cache so older runs aren't reused after upgrades."""
    h = hashlib.blake2b(_enrich_system_prompt().encode(), digest_size=4).hexdigest()
    return f"{model_id}#{h}"


# ── Public API ───────────────────────────────────────────────────

def enrich_file(
    *,
    path: str,
    filename: str,
    kind: str,
    content_snippet: str,
    content_hash: str,
    llm_call: Callable[..., str],
    model_id: str = "gemma-local",
    store: VectorStore | None = None,
    verbose: bool = True,
) -> dict:
    """Return a validated metadata dict for *path*, hitting the cache if possible.

    The `llm_call` signature must accept (messages, max_tokens, *, response_format=None)
    — `aitools._llm_call` already does. We pass `response_format={"type":"json_object"}`
    to nudge the local model toward valid JSON.
    """
    store = store or get_default_store()
    sig = _model_signature(model_id)

    cached = store.get_metadata(path, content_hash)
    if cached is not None and cached.get("metadata_model") == sig:
        return cached["metadata"]

    messages = [
        {"role": "system", "content": _enrich_system_prompt()},
        {"role": "user",   "content": _build_user_prompt(filename, kind, content_snippet)},
    ]
    raw = ""
    for attempt in range(2):
        try:
            raw = llm_call(
                messages,
                max_tokens=1024,
                response_format={"type": "json_object"},
            )
        except TypeError:
            # Fallback for callers that don't support response_format kwargs.
            raw = llm_call(messages, 1024)
        if raw and raw.strip():
            break
        if verbose:
            print(f"[ENRICH] {filename}: empty response on attempt {attempt + 1}, retrying")

    obj = _extract_first_json_object(raw or "")
    if obj is None:
        if verbose:
            print(f"[ENRICH] {filename}: parse failed, raw={raw[:160]!r}")
        # Synthesize a minimum-viable record so downstream stages keep working.
        obj = {
            "title": os.path.splitext(filename)[0][:80] or filename,
            "domain": "other",
            "topics": [],
            "summary": (content_snippet or "")[:200].strip(),
            "language": "unknown",
            "key_entities": [],
        }

    meta = _validate_metadata(obj)
    if verbose:
        print(
            f"[ENRICH] {filename}: domain={meta['domain']} "
            f"title={meta['title']!r} topics={meta['topics']}"
        )

    # UPDATE the metadata fields ONLY, preserving extracted_text and other fields
    store.update_file_metadata(
        path=path,
        domain=meta.get("domain"),
        summary=meta.get("summary"),
        metadata={**meta, "metadata_model": sig},
    )
    return meta
