"""
llm_clustering.py — High-performance LLM-based file categorization.

Organizes files by sending extracted metadata to an LLM in optimized batches.
Ensures semantic coherence, global file uniqueness, and strict folder naming.
"""

from __future__ import annotations
import json
import os
import re
from typing import Callable

# ── Configuration ────────────────────────────────────────────────

BATCH_SIZE = 15 
MAX_OUTPUT_TOKENS = 4096 

UNMATCHED_NAME = "Uncategorized"
BANNED_NAMES = {"miscellaneous", "misc", "other", "others", "files", "uncategorized", "general", "extra", "folder", "root"}

CATEGORIZE_SYSTEM = (
    "You are a professional file archivist and organization expert.\n"
    "Your goal is to organize a list of files into a logical structure by grouping them into folders.\n\n"
    "CRITICAL GUIDELINES:\n"
    "1. SUBJECT-MATTER FOCUS: Name folders based on their core SUBJECT MATTER (the 'what'), not the media format or file type (the 'how'). Never append format-specific suffixes like 'Images', 'Photography', 'Documents', 'Files', or 'Notes' to the folder name (e.g., use 'Astronomy' rather than 'Astronomy Images').\n"
    "2. TAXONOMIC BREADTH: Choose folder names at a standard level of abstraction. Prefer recognizable, broad category names over hyper-specific or narrow terms that exclude closely related documents.\n"
    "3. SEMANTIC GROUPING: Group files based on actual content, topic, and purpose, not their file extension or visual type (e.g. screenshots should be categorized by what they depict, not grouped together as screenshots).\n"
    "4. CONSISTENCY: If existing folders are provided, prioritize using them.\n"
    "5. UNMATCHED: If a file doesn't fit any group, put its ID in the 'unmatched' list.\n\n"
    "Output ONLY a valid JSON object: {\"folders\": {\"Name\": [ids], ...}, \"unmatched\": [ids]}"
)

CATEGORIZE_SYSTEM_PREDEFINED = (
    "You are a professional file archivist and organization expert.\n"
    "Your goal is to organize a list of files by grouping them into a PREDEFINED set of folders.\n\n"
    "CRITICAL GUIDELINES:\n"
    "1. STRICT SEMANTIC MATCHING: Only assign a file to a predefined folder if it is a strong, clear, and direct match. If a file is only tangentially related (e.g., a wilderness survival book is NOT an 'Animal' file, and a physics paper is NOT a 'Medical' file), you MUST ignore it. Do not force fit files.\n"
    "2. TEMPORAL MATCHING: If a folder name contains a month (e.g., 'March Invoices', 'march ınvıces') or quarter (e.g., 'Q1 Invoices'), you MUST check the document date, summary, or title. If the document is an invoice (or bill/receipt) and its date is in March, it is a direct match and MUST be placed in the March folder.\n"
    "3. PREDEFINED FOLDERS ONLY: Do not invent new folder names. Only use the exact predefined folder names as keys in the 'folders' object.\n"
    "4. REASONING: You must explain your assignment logic step-by-step for each file in the 'reasoning' field before listing the folders, ensuring you evaluate dates for temporal folders.\n"
    "5. IGNORE UNMATCHED: If a file does not clearly fit any predefined folder, completely ignore it. Do not list its ID under any folder.\n\n"
    "Output ONLY a valid JSON object formatted EXACTLY as:\n"
    "{\"reasoning\": \"Your detailed step-by-step logic here...\", \"folders\": {\"Predefined Name\": [ids], ...}}"
)


MERGE_SYSTEM = (
    "You are a professional taxonomist and file organization expert.\n"
    "Your task is to merge similar or related folder groups into a clean, unified folder structure.\n\n"
    "CRITICAL GUIDELINES:\n"
    "1. HYPERNYM RULE (VALID MERGING): When merging folders, the unified name must be a valid hypernym (a broader umbrella term) that encompasses all files in both folders. If the only possible umbrella term is too vague or generic (e.g. 'Miscellaneous', 'General', 'Mixed'), the folders are conceptually too distant and MUST NOT be merged.\n"
    "2. SUBJECT-MATTER ORIENTATION: Ensure unified names are based on subject matter. Strip any format-specific suffixes (like 'Photography', 'Documents', 'Notes') when unifying groups of different formats.\n"
    "3. COHERENCE & DRIFT PREVENTION: Do not merge folders representing distinct intellectual disciplines or unrelated activities under a single specific discipline's name. They must remain separate unless they naturally merge into a standard, well-defined broader discipline.\n\n"
    "Output ONLY a valid JSON object mapping original names to the merged/unified name:\n"
    "{\"merge_map\": {\"Original Name\": \"Unified Name\", ...}}"
)


# ── Helpers ──────────────────────────────────────────────────────

def _sanitize_name(name: str) -> str:
    """Clean up folder names to be OS-safe and professional."""
    name = re.sub(r'[\\/:*?"<>|\r\n\t]+', "", name).strip()
    name = name.strip(" .-_'\"`!?,;:()[]{}")
    name = re.sub(r"\s+", " ", name)
    # Remove common filler prefixes
    name = re.sub(r"^(a|an|the|this|category|folder|group|cluster)\s+", "", name, flags=re.IGNORECASE)
    name = name.title()
    return name[:40].rstrip() or "Folder"

def _parse_json(raw: str) -> dict | None:
    """Robust JSON extraction from LLM output."""
    text = raw.strip()
    if not text: return None
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence: text = fence.group(1)
    else:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m: text = m.group(0)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except: return None

# ── Prompt Builders ──────────────────────────────────────────────

def _build_file_entry(idx: int, filename: str, meta: dict) -> str:
    """Build a compact one-line file description for the LLM."""
    title = meta.get("title", "")
    domain = meta.get("domain", "")
    topics = ", ".join(meta.get("topics", []) or [])
    summary = (meta.get("summary", "") or "")[:200]
    parts = [f"title={title!r}"]
    if domain and domain != "other": parts.append(f"domain={domain}")
    if topics: parts.append(f"topics=[{topics}]")
    if summary: parts.append(f"summary={summary!r}")
    return f"[{idx}] {filename} | {'; '.join(parts)}"

def _build_categorize_prompt(files: list[tuple[int, str, dict]], batch_label: str, folder_names: list[str] | None, existing_folders: list[str] | None, min_folder_size: int) -> str:
    entries = [_build_file_entry(i, name, meta) for i, name, meta in files]
    existing_str = f"IMPORTANT: Use these existing folders if they fit: {', '.join(existing_folders)}.\n" if existing_folders else ""
    
    if folder_names:
        # Quote multi-word names so LLM treats them as single units
        quoted_names = [f'"{n}"' if ' ' in n else n for n in folder_names]
        header = (
            f"Assign these {len(files)} files to the appropriate predefined folders: {', '.join(quoted_names)}.\n"
            f"CRITICAL: Use folder names EXACTLY as given above (including spaces). "
            f"If a file DOES NOT clearly belong to ANY of these predefined folders, DO NOT assign it. "
            f"Simply ignore it and DO NOT include its ID anywhere in your JSON output.\n"
            f"To ensure accurate and consistent categorization, write a step-by-step 'reasoning' field in your JSON BEFORE the 'folders' field.\n"
        )
    else:
        header = f"Analyze and categorize these {len(files)} files into a logical folder structure. {existing_str}Min folder size: {min_folder_size}.\n"

    if batch_label: header = f"[Batch {batch_label}] " + header
    return header + "\nFiles:\n" + "\n".join(entries) + "\n\nJSON output:"

# ── Core Logic ───────────────────────────────────────────────────

def _normalize_lookup_key(s: str) -> str:
    """Normalize string for robust matching, replacing Turkish characters with English equivalents."""
    s = s.strip().lower()
    # Remove combining dot above (often resulting from Turkish uppercase İ -> lowercase)
    s = s.replace("\u0307", "")
    # Replace Turkish dotless i (ı) with English i
    s = s.replace("ı", "i")
    # Replace Turkish dotted capital I (İ) with English i
    s = s.replace("İ", "i")
    return s

def _match_folder_name(raw_name: str, folder_names: list[str]) -> str:
    """Matches a raw name from LLM against predefined folder names using exact and fuzzy matching."""
    import difflib
    if not folder_names:
        return raw_name
    
    raw_clean = raw_name.strip()
    raw_lower = raw_clean.lower()
    
    # 1. Case-insensitive exact match
    for original_name in folder_names:
        if original_name.strip().lower() == raw_lower:
            return original_name
            
    # 2. Normalized exact match (Turkish characters resolved)
    norm_raw = _normalize_lookup_key(raw_clean)
    normalized_map = {_normalize_lookup_key(n): n for n in folder_names}
    if norm_raw in normalized_map:
        return normalized_map[norm_raw]
        
    # 3. Fuzzy match on normalized names using difflib
    possibilities = list(normalized_map.keys())
    matches = difflib.get_close_matches(norm_raw, possibilities, n=1, cutoff=0.5)
    if matches:
        return normalized_map[matches[0]]
        
    return UNMATCHED_NAME

def _categorize_single_batch(files, llm_call, batch_label, folder_names=None, existing_folders=None, min_folder_size=1) -> dict[str, list[int]]:
    prompt = _build_categorize_prompt(files, batch_label, folder_names, existing_folders, min_folder_size)
    system_prompt = CATEGORIZE_SYSTEM_PREDEFINED if folder_names else CATEGORIZE_SYSTEM
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
    
    try:
        raw = llm_call(messages, max_tokens=MAX_OUTPUT_TOKENS, response_format={"type": "json_object"})
    except:
        raw = llm_call(messages, MAX_OUTPUT_TOKENS)

    obj = _parse_json(raw or "")
    if not obj: return {}

    folders_raw = obj.get("folders", {})
    if not isinstance(folders_raw, dict): return {}

    folders: dict[str, list[int]] = {}
    
    for name, ids in folders_raw.items():
        if not isinstance(ids, list): continue
        raw_name = str(name).strip()
        
        # Case-insensitive + normalized match against allowed folder names
        if folder_names is not None:
            clean_name = _match_folder_name(raw_name, folder_names)
        else:
            clean_name = raw_name
        
        try:
            clean_ids = [int(x) for x in ids]
            if clean_ids: folders.setdefault(clean_name, []).extend(clean_ids)
        except: pass

    # Collect unmatched
    unmatched = obj.get("unmatched", [])
    if isinstance(unmatched, list):
        for x in unmatched:
            try: folders.setdefault(UNMATCHED_NAME, []).append(int(x))
            except: pass
    return folders

def _get_folder_description(ids: list[int], files_meta: list[dict]) -> str:
    """Helper to extract sample filenames and top topics for a folder to guide the merging LLM."""
    filenames = []
    topics_set = set()
    for fid in ids:
        idx = fid - 1
        if 0 <= idx < len(files_meta):
            meta = files_meta[idx]
            filenames.append(meta.get("filename", ""))
            topics = meta.get("topics", [])
            if topics:
                topics_set.update(topics)
            else:
                dom = meta.get("domain")
                if dom and dom != "other":
                    topics_set.add(dom)
                    
    sample_files = ", ".join(filenames[:3])
    if len(filenames) > 3:
        sample_files += "..."
        
    sample_topics = ", ".join(list(topics_set)[:4])
    
    desc_parts = []
    if sample_files:
        desc_parts.append(f"files: {sample_files}")
    if sample_topics:
        desc_parts.append(f"topics: {sample_topics}")
        
    return " | ".join(desc_parts)

def _merge_batch_results(all_folders, files_meta, llm_call, existing_folders=None, min_folder_size=1) -> dict[str, list[int]]:
    if not all_folders: return {}
    
    lines = []
    for i, folders in enumerate(all_folders):
        folder_strs = []
        for name, ids in folders.items():
            if name == UNMATCHED_NAME:
                continue
            desc = _get_folder_description(ids, files_meta)
            desc_str = f" [{desc}]" if desc else ""
            folder_strs.append(f"'{name}'({len(ids)}){desc_str}")
        if folder_strs:
            lines.append(f"Batch {i+1}: " + ", ".join(folder_strs))
    
    existing_str = ""
    if existing_folders:
        existing_str = f"IMPORTANT: Prioritize merging smaller folder groups (size 1 or 2) into these existing folders if they semantically fit: {', '.join(existing_folders)}.\n\n"
        
    prompt = f"Merge these folder groups. Min size: {min_folder_size}.\n\n{existing_str}" + "\n".join(lines) + "\n\nJSON output:"
    messages = [{"role": "system", "content": MERGE_SYSTEM}, {"role": "user", "content": prompt}]
    
    try:
        raw = llm_call(messages, max_tokens=1024, response_format={"type": "json_object"})
    except:
        raw = llm_call(messages, 1024)

    merge_obj = _parse_json(raw or "")
    merge_map = {str(k): str(v) for k, v in merge_obj.get("merge_map", {}).items()} if merge_obj else {}

    merged: dict[str, list[int]] = {}
    for folders in all_folders:
        for name, ids in folders.items():
            unified = merge_map.get(name, name)
            merged.setdefault(unified, []).extend(ids)

    seen_ids = set()
    final: dict[str, list[int]] = {}
    other_folders = [n for n in merged if n != UNMATCHED_NAME]
    
    for name in other_folders + ([UNMATCHED_NAME] if UNMATCHED_NAME in merged else []):
        target_name = UNMATCHED_NAME if name.lower() in BANNED_NAMES else name
        unique_ids = []
        for fid in merged[name]:
            if fid not in seen_ids:
                unique_ids.append(fid)
                seen_ids.add(fid)
        if unique_ids:
            final.setdefault(target_name, []).extend(unique_ids)
    return final

def llm_categorize_files(files_meta, llm_call, batch_size=BATCH_SIZE, folder_names=None, existing_folders=None, min_folder_size=1, verbose=True, is_cancelled: Callable[[], bool] | None = None) -> dict[str, list[str]]:
    n = len(files_meta)
    if n == 0: return {}
    indexed = [(i + 1, fm.get("filename", ""), fm) for i, fm in enumerate(files_meta)]

    # Dynamic batching
    if n > 200:
        by_domain = {}
        for item in indexed:
            dom = item[2].get("domain", "other")
            by_domain.setdefault(dom, []).append(item)
        batches = []
        for items in by_domain.values():
            for i in range(0, len(items), batch_size): batches.append(items[i:i + batch_size])
    else:
        batches = [indexed[i:i + batch_size] for i in range(0, n, batch_size)]

    all_folders = []
    for bi, batch in enumerate(batches):
        if is_cancelled and is_cancelled():
            if verbose: print("[LLM_CLUSTER] Cancellation requested, stopping batches.")
            return {}
        label = f"{bi+1}/{len(batches)}" if len(batches) > 1 else ""
        res = _categorize_single_batch(batch, llm_call, label, folder_names, existing_folders, min_folder_size)
        if res: all_folders.append(res)

    if not all_folders: return {}
    
    if folder_names is not None:
        # Predefined folders mode: merge directly in Python and keep exact names
        merged_raw = {}
        for folders in all_folders:
            for name, ids in folders.items():
                merged_raw.setdefault(name, []).extend(ids)
        
        seen_ids = set()
        merged = {}
        other_folders = [n for n in merged_raw if n != UNMATCHED_NAME]
        for name in other_folders + ([UNMATCHED_NAME] if UNMATCHED_NAME in merged_raw else []):
            unique_ids = []
            for fid in merged_raw[name]:
                if fid not in seen_ids:
                    unique_ids.append(fid)
                    seen_ids.add(fid)
            if unique_ids:
                merged[name] = unique_ids
    else:
        # Clustering mode: use LLM to merge similar folder concepts
        merged = _merge_batch_results(all_folders, files_meta, llm_call, existing_folders, min_folder_size)

    id_to_path = {i + 1: fm.get("path", "") for i, fm in enumerate(files_meta)}
    result = {}
    for name, ids in merged.items():
        paths = [id_to_path[fid] for fid in ids if fid in id_to_path]
        if paths: result[name] = paths

    # Final cleanup: Small folders are dissolved into orphans, 
    # but we DO NOT return orphans in the final dict to avoid creating an "Uncategorized" folder card in the UI.
    final_res = {}
    orphans = result.pop(UNMATCHED_NAME, [])
    
    # Normalize existing folders for comparison
    existing_normalized = set(_normalize_lookup_key(x) for x in (existing_folders or []))
    
    for name, paths in result.items():
        # Do not enforce min_folder_size if folders are predefined,
        # OR if the folder already exists in the directory (meaning we are just adding files to an existing category)
        is_existing = _normalize_lookup_key(name) in existing_normalized
        if folder_names is None and not is_existing and len(paths) < min_folder_size:
            orphans.extend(paths)
        else:
            final_res[name] = paths
    
    # We deliberately omit the orphans (Uncategorized) from the final dictionary.
    # The UI will see they are not in any folder and keep them in the default area.
    if verbose: 
        print(f"[LLM_CLUSTER] Final: {len(final_res)} folders. {len(orphans)} files left in default area.")
    
    return final_res
