import os
import numpy as np
import threading
from pathlib import Path
from typing import Callable

from vectorstore import VectorStore, get_default_store

# -- Public model identity ----------------------------------------------------
import config
HARRIER_MODEL_ID = config.HARRIER_MODEL_ID
ONNX_DIR = Path(config.HARRIER_ONNX_DIR)
import sys

# Inject CUDA DLL paths for Windows if packaged or using site-packages
if os.name == 'nt':
    try:
        import sys
        if getattr(sys, 'frozen', False):
            meipass = getattr(sys, '_MEIPASS', None)
            if meipass:
                os.environ['PATH'] = meipass + os.pathsep + os.environ.get('PATH', '')
                os.add_dll_directory(meipass)
        else:
            import site as _site
            extra_paths = []
            for sp in _site.getsitepackages():
                sp_path = Path(sp)
                for candidate in [sp_path, sp_path / 'Lib' / 'site-packages']:
                    nvidia_base = candidate / 'nvidia'
                    if nvidia_base.exists():
                        for p in sorted(nvidia_base.glob('*/bin')):
                            extra_paths.append(str(p))
                    ort_capi = candidate / 'onnxruntime' / 'capi'
                    if ort_capi.exists():
                        extra_paths.append(str(ort_capi))
            
            if extra_paths:
                os.environ['PATH'] = os.pathsep.join(extra_paths) + os.pathsep + os.environ.get('PATH', '')
                for p in extra_paths:
                    try:
                        os.add_dll_directory(p)
                    except Exception:
                        pass
    except Exception as e:
        print(f'[Embedding] DLL path discovery warning: {e}')

SEARCH_QUERY_INSTRUCTION = 'Given a question, retrieve files whose contents answer the question'

def _format_instruct(task: str, query: str) -> str:
    if task:
        return f'Instruct: {task}\nQuery: {query}'
    return query

# -- Encoding primitives (ONNX Runtime Native) ---------------------------

_tokenizer = None
_ort_sess = None
_ort_input_names = []
_model_lock = threading.Lock()
_load_error = None

def _load_model():
    global _tokenizer, _ort_sess, _ort_input_names, _load_error
    if _ort_sess is not None:
        return

    with _model_lock:
        if _ort_sess is not None: # Double-check after lock
            return
            
        from tokenizers import Tokenizer
        import onnxruntime as ort
        
        print(f'[Embedding] Initializing ONNX Model for {HARRIER_MODEL_ID}...')
        
        model_path = ONNX_DIR / 'model.onnx'
        if not model_path.exists():
            _load_error = f"ONNX file not found at {model_path}"
            print(f'[Embedding] ERROR: {_load_error}')
            return
            
        try:
            print('[Embedding] Loading ONNX model with native providers...')
            session_options = ort.SessionOptions()
            session_options.log_severity_level = 3 # Only errors
            
            # DLL paths were injected at module load time.

            # Get available providers and prioritize CUDA -> DirectML (DML) -> CPU
            available = ort.get_available_providers()
            providers = []
            
            if 'CUDAExecutionProvider' in available:
                providers.append('CUDAExecutionProvider')
            
            if 'DmlExecutionProvider' in available:
                providers.append('DmlExecutionProvider')
                
            providers.append('CPUExecutionProvider')
            
            print(f'[Embedding] Attempting providers: {providers}')
            _ort_sess = ort.InferenceSession(str(model_path), sess_options=session_options, providers=providers)
            _ort_input_names = [i.name for i in _ort_sess.get_inputs()]
            
            # Check active provider
            active_providers = _ort_sess.get_providers()
            if "CUDAExecutionProvider" in active_providers:
                device_str = "GPU (CUDA)"
            elif "DmlExecutionProvider" in active_providers:
                device_str = "GPU (DirectML)"
            else:
                device_str = "CPU"
            
            # Load tokenizer locally using the Rust-based tokenizers library
            # This is 100x lighter than the transformers library.
            tokenizer_path = ONNX_DIR / 'tokenizer.json'
            if not tokenizer_path.exists():
                _load_error = f"tokenizer.json not found at {tokenizer_path}"
                print(f'[Embedding] ERROR: {_load_error}')
                return
                
            _tokenizer = Tokenizer.from_file(str(tokenizer_path))
            # Enable padding and truncation similar to the transformer settings
            _tokenizer.enable_padding(direction='right', pad_id=0, pad_token='[PAD]')
            _tokenizer.enable_truncation(max_length=4096)
            
            print(f'[Embedding] Model ready! Primary device: {device_str}')
            _load_error = None
        except Exception as e:
            _load_error = str(e)
            print(f'[Embedding] FAILED to load model: {e}')
            _ort_sess = None

def _encode_local(texts: list[str], instruction: str | None, batch_size: int = 4, cancel_check: Callable[[], bool] | None = None) -> np.ndarray:
    _load_model()
    
    with _model_lock:
        sess = _ort_sess
        tok = _tokenizer
        input_names = list(_ort_input_names) if _ort_input_names else []
        
    if sess is None or tok is None:
        print(f'[Embedding] Encoding skipped (model not loaded: {_load_error})')
        return np.zeros((len(texts), 1024), dtype=np.float32)
        
    # 1. Store original indices and sort by length to minimize padding overhead
    indexed_texts = sorted(enumerate(texts), key=lambda x: len(x[1]))
    sorted_texts = [x[1] for x in indexed_texts]
    original_indices = [x[0] for x in indexed_texts]
    
    # 1b. Safety: Limit to 512 tokens
    tok.enable_truncation(max_length=512)
    tok.enable_padding(pad_id=0, pad_token="[PAD]") # adaptive padding within batch
    
    all_embeddings_sorted = []
    
    # 2. Process sorted batches
    for i in range(0, len(texts), batch_size):
        if cancel_check and cancel_check():
            print('[Embedding] Job cancelled, aborting encode loop.')
            break
        batch_texts = sorted_texts[i : i + batch_size]
        formatted_texts = [_format_instruct(instruction, t) for t in batch_texts]
        
        # Signal activity to watchdog to prevent premature unloading
        try:
            from aitools import ping_activity
            ping_activity()
        except: pass
        
        try:
            import time
            t0 = time.perf_counter()
            
            # Use tokenizers.encode_batch for high performance
            encodings = tok.encode_batch(formatted_texts)
            t1 = time.perf_counter()
            
            input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
            
            bs, seq_len = input_ids.shape
            if seq_len == 0:
                all_embeddings_sorted.append(np.zeros((bs, 1024), dtype=np.float32))
                continue

            ort_inputs = {
                'input_ids': input_ids,
                'attention_mask': attention_mask
            }
            if 'position_ids' in input_names:
                ort_inputs['position_ids'] = np.broadcast_to(np.arange(seq_len, dtype=np.int64), (bs, seq_len))
                
            with _model_lock:
                outputs = sess.run(None, ort_inputs)
            t2 = time.perf_counter()
            
            # Performance logging
            if i % (batch_size * 10) == 0: # Reduce log spam for large batches
                print(f"[Perf] Batch {i//batch_size}: Tokenize: {(t1-t0)*1000:.1f}ms | Inference: {(t2-t1)*1000:.1f}ms (seq_len: {seq_len})")
            
            token_embeddings = outputs[0]
            # attention_mask is already a numpy array
            sequence_lengths = np.maximum(attention_mask.sum(axis=1) - 1, 0)
            pooled_output = token_embeddings[np.arange(bs), sequence_lengths, :]
            
            norms = np.linalg.norm(pooled_output, axis=1, keepdims=True)
            all_embeddings_sorted.append(pooled_output / np.clip(norms, a_min=1e-9, a_max=None))
            
        except Exception as e:
            print(f'[Embedding] Batch error ({e}), retrying sequentially...')
            try:
                for text in batch_texts:
                    formatted = _format_instruct(instruction, text)
                    encoding = tok.encode(formatted)
                    input_ids = np.array([encoding.ids], dtype=np.int64)
                    attention_mask = np.array([encoding.attention_mask], dtype=np.int64)
                    
                    ort_inputs = {
                        'input_ids': input_ids,
                        'attention_mask': attention_mask
                    }
                    if 'position_ids' in input_names:
                        ort_inputs['position_ids'] = np.arange(input_ids.shape[1], dtype=np.int64).reshape(1, -1)
                    
                    with _model_lock:
                        outputs = sess.run(None, ort_inputs)
                    vec = outputs[0][0, -1, :]
                    norm = np.linalg.norm(vec)
                    all_embeddings_sorted.append((vec / max(norm, 1e-9)).reshape(1, -1))
            except Exception as e2:
                print(f'[Embedding] Critical batch failure: {e2}')
                all_embeddings_sorted.append(np.zeros((len(batch_texts), 1024), dtype=np.float32))
    
    if not all_embeddings_sorted:
        return np.zeros((len(texts), 1024), dtype=np.float32)
        
    # 3. Re-sort back to original order
    stacked_embeddings = np.vstack(all_embeddings_sorted)
    # Create an empty array to hold the final result
    final_embeddings = np.zeros_like(stacked_embeddings)
    # Place each embedding back into its original position
    for i, orig_idx in enumerate(original_indices):
        final_embeddings[orig_idx] = stacked_embeddings[i]
        
    return final_embeddings.astype(np.float32)

def is_loaded() -> bool:
    return _ort_sess is not None


def get_device_info() -> dict:
    """Return active ONNX Runtime execution provider (after load)."""
    _load_model()
    if _ort_sess is None:
        return {"loaded": False, "provider": None, "error": _load_error}
    providers = _ort_sess.get_providers()
    if "CUDAExecutionProvider" in providers:
        label = "GPU (CUDA)"
    elif "DmlExecutionProvider" in providers:
        label = "GPU (DirectML)"
    else:
        label = "CPU"
    return {"loaded": True, "provider": label, "providers": providers, "error": _load_error}


def force_load() -> bool:
    """Explicitly trigger model loading and return success status."""
    _load_model()
    return _ort_sess is not None

def unload_model() -> None:
    """Unload the ONNX session to free VRAM during idle periods."""
    global _ort_sess, _tokenizer
    with _model_lock:
        if _ort_sess is not None:
            print('[Embedding] Idle timeout: Unloading ONNX model to free VRAM.')
            _ort_sess = None
            _tokenizer = None

def encode_documents(texts: list[str], batch_size: int = 4, cancel_check: Callable[[], bool] | None = None) -> np.ndarray:
    if not texts: return np.zeros((0, 0), dtype=np.float32)
    return _encode_local(texts, instruction=None, batch_size=batch_size, cancel_check=cancel_check)

def encode_search_query(query: str) -> np.ndarray:
    if not query.strip(): return np.zeros((1024,), dtype=np.float32)
    arr = _encode_local([query], instruction=SEARCH_QUERY_INSTRUCTION)
    return arr[0] if len(arr) > 0 else np.zeros(1024, dtype=np.float32)

# -- Chunking -----------------------------------------------------------------

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    if not text or len(text) < chunk_size:
        return [text] if text else []
    
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start += (chunk_size - overlap)
    return chunks

# -- Cached, file-aware embedding ---------------------------------------------

def _model_tag() -> str:
    return f"{HARRIER_MODEL_ID}#document"

# -- Batch Multi-file embedding -----------------------------------------------

def embed_files_batch(
    files_data: list[dict],
    store: VectorStore | None = None,
    job_id: str | None = None,
    progress_cb: Callable[[str, float, str], None] | None = None,
) -> int:
    """Process multiple files with step-by-step progress reporting."""
    store = store or get_default_store()
    model_tag = _model_tag()
    
    from aitools import is_job_cancelled
    cancel_check = (lambda: is_job_cancelled(job_id)) if job_id else None
    
    from vectorstore import hash_file_quick
    
    total_files = len(files_data)
    processed_count = 0
    
    for idx, f in enumerate(files_data):
        if cancel_check and cancel_check():
            break
            
        path = f['path']
        text = f['text']
        prefix = f.get('context_prefix', '')
        filename = os.path.basename(path)
        
        if progress_cb:
            # Scale from 70% to 100% during the indexing phase
            pct = 70.0 + 30.0 * (idx / max(total_files, 1))
            progress_cb("indexing", pct, f"Optimizing {filename} ({idx+1}/{total_files})...")
            
        try:
            st = os.stat(path)
            chash = hash_file_quick(path, st.st_size, st.st_mtime)
        except OSError:
            continue
            
        existing = store.get_chunks(path, model_tag, content_hash=chash)
        if existing:
            continue # Already in cache
            
        chunks = chunk_text(text)
        if not chunks:
            continue
            
        processed_chunks = [f"{prefix}\n\n{c}" if prefix else c for c in chunks]
        
        # Encode chunks for this single file
        file_vecs = encode_documents(processed_chunks, cancel_check=cancel_check)
        if cancel_check and cancel_check():
            break
            
        store.clear_chunks(path, model_tag)
        entries = []
        for c_idx, (chunk_txt, vec) in enumerate(zip(chunks, file_vecs)):
            entries.append({
                "file_path": path,
                "chunk_index": c_idx,
                "text": chunk_txt,
                "embedding": vec,
                "model_id": model_tag
            })
        store.upsert_chunks_batch(entries)
        processed_count += 1
        
    return processed_count
