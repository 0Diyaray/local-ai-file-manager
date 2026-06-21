import os
import re
import time
from typing import Any
from vectorstore import get_default_store
from aitools import call_llm, ensure_server
from embedding import HARRIER_MODEL_ID, encode_search_query

# ── Retrieval ──────────────────────────────────────────────────

def _get_query_vector(query: str) -> list[float]:
    """Embed the user question using the Harrier search-query instruction."""
    return encode_search_query(query).tolist()


def search_files(query: str, top_k: int = 15, scope_prefix: str | None = None) -> list[dict]:
    store = get_default_store()
    qvec = _get_query_vector(query)
    
    # We tag the model for better metadata tracking in the vector store
    model_tag = f"{HARRIER_MODEL_ID}#document"
    
    hits = store.hybrid_search(
        query_text=query,
        query_vector=qvec,
        model_id=model_tag,
        top_k=max(top_k * 10, 500), # Get more hits to allow for deduplication and prevent large files from crowding out small ones
        scope_prefix=scope_prefix
    )
    
    # Deduplicate by path, keeping the highest score, and prune nonexistent files
    unique_hits = {}
    for h in hits:
        path = h["path"]
        if not os.path.exists(path):
            try:
                store.delete_path(path)
            except Exception as e:
                print(f"[VectorStore] Failed to prune missing path {path}: {e}")
            continue
        if path not in unique_hits or h.get("combined_score", 0) > unique_hits[path].get("combined_score", 0):
            unique_hits[path] = h
            
    # Sort again and limit to top_k
    final_results = list(unique_hits.values())
    final_results.sort(key=lambda x: x.get("combined_score", 0), reverse=True)
    
    return final_results[:top_k]



# ── Answer generation ────────────────────────────────────────────

_RAG_SYSTEM = (
    "You are a local AI assistant. Your goal is to answer the user's question strictly in English using ONLY the provided document snippets.\n\n"
    "Structure your response as follows:\n"
    "Answer: [Your clear, direct answer here]\n\n"
    "Rules:\n"
    "1. Always start your response with 'Answer: '.\n"
    "2. Base your answer ONLY on the provided context. If the context does not contain the answer, state that you cannot find it.\n"
    "3. If multiple snippets are provided, focus only on the ones that are relevant to the user's question. Ignore irrelevant snippets or index pages.\n"
    "4. Cite the source index as [N] at the end of each sentence that uses information from Source [N].\n"
    "5. Reply strictly in English.\n"
    "6. Do not use markdown bolding (**). Output plain text or simple bullet points if listing information."
)

# ── Token / context budget constants ─────────────────────────────
# Model context window is 16384 on llama-server, but we keep context budget
# reasonable to ensure fast prompt processing (prefill latency) locally.
_MAX_SNIPPET_CHARS  = 6000  # Cap per individual snippet (accommodates window of chunks)
_MAX_CONTEXT_CHARS  = 12000 # Cap for the total hits block passed to LLM
_RAG_MAX_TOKENS     = 1024  # Answer budget (no thinking, so safe)


def merge_chunks(chunks: list[dict], overlap: int = 150) -> str:
    """Merge contiguous chunks by stripping the overlapping character prefix.
    If there are gaps in chunk_index, they are joined with a visual separator.
    """
    if not chunks:
        return ""
    sorted_chunks = sorted(chunks, key=lambda x: x["chunk_index"])
    
    merged = sorted_chunks[0]["text"]
    last_idx = sorted_chunks[0]["chunk_index"]
    
    for c in sorted_chunks[1:]:
        curr_idx = c["chunk_index"]
        text = c["text"]
        if curr_idx == last_idx + 1:
            if len(text) > overlap:
                merged += text[overlap:]
            else:
                merged += text
        else:
            merged += "\n\n... [gap] ...\n\n" + text
        last_idx = curr_idx
    return merged


def retrieve_raw_chunks(query: str, top_k: int = 10, scope_prefix: str | None = None) -> list[dict]:
    """Retrieve raw matching chunks (without path deduplication) for RAG."""
    store = get_default_store()
    qvec = _get_query_vector(query)
    model_tag = f"{HARRIER_MODEL_ID}#document"
    
    # Retrieve top_k * 3 chunks to have a rich pool of candidates
    hits = store.hybrid_search(
        query_text=query,
        query_vector=qvec,
        model_id=model_tag,
        top_k=top_k * 3,
        scope_prefix=scope_prefix
    )
    
    # Prune hits belonging to non-existent files
    valid_hits = []
    for h in hits:
        path = h["path"]
        if not os.path.exists(path):
            try:
                store.delete_path(path)
            except Exception as e:
                print(f"[VectorStore] Failed to prune missing path {path}: {e}")
            continue
        valid_hits.append(h)
        
    return valid_hits


def answer(query: str, top_k: int = 10, scope_prefix: str | None = None) -> dict:
    """The main RAG entry point: Retrieve -> Prompt -> Generate."""
    # Retrieve raw hits without strict path-level deduplication
    hits = retrieve_raw_chunks(query, top_k=top_k, scope_prefix=scope_prefix)

    # Filter hits to discard low-scoring noise
    if hits:
        max_score = max(h.get("combined_score", 0) for h in hits)
        hits = [h for h in hits if h.get("combined_score", 0) >= max(0.45, max_score * 0.7)]

    if not hits:
        return {
            "answer": "I couldn't find any relevant information in your indexed files.",
            "sources": []
        }

    # 1. Group hits by path
    grouped_hits = {}
    for h in hits:
        path = h["path"]
        if path not in grouped_hits:
            grouped_hits[path] = []
        grouped_hits[path].append(h)

    # Sort files by their highest chunk score
    sorted_paths = sorted(
        grouped_hits.keys(),
        key=lambda p: max(h.get("combined_score", 0) for h in grouped_hits[p]),
        reverse=True
    )

    # 2. Build unique_sources for the UI and map paths to indices
    unique_sources = []
    path_to_idx = {}
    store = get_default_store()
    model_tag = f"{HARRIER_MODEL_ID}#document"
    for path in sorted_paths:
        idx = len(unique_sources) + 1
        path_to_idx[path] = idx
        path_hits = grouped_hits[path]
        is_pdf = path.lower().endswith(".pdf")
        
        # --- Page detection (PDFs only) ---
        # Strategy: find the page number of the BEST SCORING chunk.
        # A chunk may not start with [Page N], so we look up the extracted_text
        # from the DB and find the last [Page N] tag before the chunk's content.
        page_num = None
        if is_pdf:
            page_num = 1  # sensible default for PDFs
            # Sort hits by score (best first) to find the most relevant chunk's page
            best_hits = sorted(path_hits, key=lambda h: h.get("combined_score", 0), reverse=True)
            for h in best_hits:
                chunk_txt = h.get("text") or ""
                # Check if the chunk itself contains a [Page N] marker
                all_pages = re.findall(r'\[Page (\d+)\]', chunk_txt)
                if all_pages:
                    # Use the LAST page marker in the chunk (closest to the matched content)
                    page_num = int(all_pages[-1])
                    break
                # Chunk has no marker — look at preceding chunks in the DB to find the page
                chunk_idx = h.get("chunk_index")
                if chunk_idx is not None:
                    try:
                        # Look back at most 20 chunks (covers ~16000 chars, ~8+ pages)
                        lookback = min(chunk_idx, 20)
                        center = max(chunk_idx - lookback // 2, 0)
                        preceding = store.get_surrounding_chunks(path, model_tag, center, window_size=lookback + 4)
                        # Walk backwards through preceding chunks to find the last [Page N]
                        for prev_chunk in sorted(preceding, key=lambda c: c["chunk_index"], reverse=True):
                            if prev_chunk["chunk_index"] > chunk_idx:
                                continue
                            prev_pages = re.findall(r'\[Page (\d+)\]', prev_chunk["text"] or "")
                            if prev_pages:
                                page_num = int(prev_pages[-1])
                                break
                    except Exception:
                        pass
                break  # Only try the best hit
                
        meta = path_hits[0].get("metadata") or {}
        unique_sources.append({
            "rank": idx,
            "path": path,
            "title": meta.get("title") or os.path.basename(path),
            "domain": path_hits[0].get("domain") or meta.get("domain") or "",
            "score": max(h.get("combined_score", 0) for h in path_hits),
            "page": page_num
        })

    # 3. Format the prompt with grouped content using dynamic windowing
    store = get_default_store()
    model_tag = f"{HARRIER_MODEL_ID}#document"
    blocks: list[str] = []
    total_chars = 0

    for path in sorted_paths:
        idx = path_to_idx[path]
        title = unique_sources[idx-1]["title"]
        domain = unique_sources[idx-1]["domain"] or "?"
        path_hits = grouped_hits[path]
        
        # Sort hits for this file by score descending to prioritize expanding the most relevant ones
        sorted_path_hits = sorted(path_hits, key=lambda x: x.get("combined_score", 0), reverse=True)
        
        # Collect and deduplicate surrounding chunks
        unique_file_chunks = {}
        for h in sorted_path_hits:
            center_idx = h.get("chunk_index")
            if center_idx is not None:
                # Fetch surrounding chunks (window size of 3 to prevent local LLM slow prefill)
                surrounding = store.get_surrounding_chunks(path, model_tag, center_idx, window_size=3)
                
                # Check if adding these chunks would exceed a threshold of 12 chunks per file
                temp_chunks = {**unique_file_chunks}
                for chunk in surrounding:
                    temp_chunks[chunk["chunk_index"]] = chunk
                
                if len(temp_chunks) <= 12:
                    unique_file_chunks = temp_chunks
                else:
                    # Limit reached: stop expanding less relevant matches in this file
                    break
            else:
                # Fallback to single chunk text if chunk_index is missing
                unique_file_chunks[0] = {"chunk_index": 0, "text": h.get("text", "")}
                break

        sorted_chunks = [unique_file_chunks[k] for k in sorted(unique_file_chunks.keys())]
        combined_text = merge_chunks(sorted_chunks, overlap=150)
        
        if len(combined_text) > _MAX_SNIPPET_CHARS:
            combined_text = combined_text[:_MAX_SNIPPET_CHARS] + "..."
            
        block = f"Source [{idx}]: {title} (Domain: {domain})\nContent:\n{combined_text}\n"
        
        if total_chars + len(block) > _MAX_CONTEXT_CHARS:
            # If we hit the limit, just stop adding entire files
            break
        
        blocks.append(block)
        total_chars += len(block)

    context = "\n---\n".join(blocks)
    user_prompt = f"Relevant Document Context:\n{context}\n\nUser Question: {query}"

    # Safety log
    print(f"[RAG] prompt chars: {len(user_prompt)} | unique files: {len(blocks)}")

    ensure_server()

    try:
        text = call_llm(
            messages=[
                {"role": "system", "content": _RAG_SYSTEM},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,
            max_tokens=_RAG_MAX_TOKENS,
            thinking=False,
        )

        return {
            "answer": (text or "").strip() or "The local model did not return an answer.",
            "sources": unique_sources[:8]
        }
    except Exception as e:
        print(f"[RAG] Error: {e}")
        return {
            "answer": f"An error occurred while generating the answer: {str(e)}",
            "sources": unique_sources[:3]
        }

