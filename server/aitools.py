"""aitools.py — Thin orchestration layer for the local AI pipeline.

Flow on `analyze_folder`:

  1. Make sure llama-server (Gemma) is up.
  2. Walk the target folder, collecting top-level files only.
  3. Extract semantic content for each file (parallel I/O, cached in SQLite).
  4. Build per-file LLM metadata (title, domain, topics, summary).
  5. LLM batch categorization — single code path for both modes:
       - No folder names given → LLM creates 3-8 folders & names them.
       - Folder names given    → LLM assigns files to those folders.
     Embedding (Harrier) is NOT used for either mode.

Embedding is ONLY used for RAG search (ask_database → rag.py).

Public entry points:
  • ask_gemma / ask_gemini — chat
  • is_llama_server_running
  • analyze_folder         — the workhorse
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from typing import Callable

# Globally bypass system proxies for urllib local connections (prevents loopback issues under Electron)
try:
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
except Exception as e:
    print(f"[LLM Config] Failed to install bypass proxy opener: {e}")


from enrich import enrich_file, _model_signature as _enrich_model_signature
from extractor import extract_many
from vectorstore import get_default_store, hash_file_quick
from embedding import is_loaded as embedder_is_loaded, HARRIER_MODEL_ID

def _enrich_meta_sig() -> str:
    """Return the same metadata_model signature that enrich.py stamps on records."""
    return _enrich_model_signature("gemma-local")

# ── Configuration & Paths ───────────────────────────────────────

if getattr(sys, 'frozen', False):
    # In PyInstaller packaged mode, PyInstaller places modules inside '_internal'.
    # Go up one directory to reach the backend root folder containing 'llama_cuda' and 'models'.
    BASE_DIR = os.path.dirname(getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__))))
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

import config
LLAMA_SERVER_URL  = config.LLAMA_SERVER_URL
LLAMA_SERVER_EXE  = config.LLAMA_SERVER_EXE
LLAMA_MODEL_PATH  = config.LLAMA_MODEL_PATH
LLAMA_MMPROJ_PATH = config.LLAMA_MMPROJ_PATH


# ── Full clustering pipeline (LLM-batch, no embeddings) ────────

_progress: dict[str, dict] = {}
_progress_lock = threading.Lock()
_cancelled_jobs: set[str] = set()
_cancelled_lock = threading.Lock()
_server_start_lock = threading.Lock()

_llm_process = None
_last_activity_time = time.time()
_watchdog_lock = threading.Lock()
_watchdog_started = False

def ping_activity() -> None:
    global _last_activity_time, _watchdog_started
    with _watchdog_lock:
        _last_activity_time = time.time()
        if not _watchdog_started:
            _watchdog_started = True
            threading.Thread(target=_idle_watchdog, daemon=True, name="IdleWatchdog").start()

def _idle_watchdog() -> None:
    global _llm_process
    from embedding import unload_model
    
    while True:
        time.sleep(10)
        with _watchdog_lock:
            idle_time = time.time() - _last_activity_time
            
        if idle_time > 3600:
            if _llm_process is not None:
                try:
                    if _llm_process.poll() is None:
                        print("[Watchdog] Models idle for 180s. Terminating LLM server to free VRAM...")
                        _llm_process.terminate()
                except Exception:
                    pass
                _llm_process = None
            
            # Unload embedding
            unload_model()

ProgressCallback = Callable[[str, float, str], None]


def make_progress_callback(job_id: str) -> ProgressCallback:
    """Return a (stage, percent, message) callback bound to *job_id*."""

    def _cb(stage: str, percent: float, message: str = "") -> None:
        with _progress_lock:
            _progress[job_id] = {
                "stage": stage,
                "percent": max(0.0, min(100.0, float(percent))),
                "message": message,
                "ts": time.time(),
            }

    _cb.job_id = job_id # Store for cancellation checks
    return _cb


def get_progress(job_id: str) -> dict | None:
    with _progress_lock:
        snap = _progress.get(job_id)
        return dict(snap) if snap else None


def clear_progress(job_id: str) -> None:
    with _progress_lock:
        _progress.pop(job_id, None)
    with _cancelled_lock:
        _cancelled_jobs.discard(job_id)


def cancel_job(job_id: str) -> None:
    with _cancelled_lock:
        _cancelled_jobs.add(job_id)


def is_job_cancelled(job_id: str | None) -> bool:
    try:
        ping_activity()
    except NameError:
        pass
    if not job_id:
        return False
    with _cancelled_lock:
        return job_id in _cancelled_jobs


# ── Server lifecycle ──────────────────────────────────────────────

def _server_alive(url: str) -> bool:
    log_file = os.path.join(BASE_DIR, "health_debug.log")
    try:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Checking: {url}/health\n")
        
        # Explicitly configure urllib to not use system proxies for local requests
        proxy_support = urllib.request.ProxyHandler({})
        opener = urllib.request.build_opener(proxy_support)
        
        with opener.open(f"{url}/health", timeout=3) as r:
            status = r.status
            content = r.read()
            if status != 200:
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(f"  -> Failed: HTTP status {status}\n")
                return False
            data = json.loads(content)
            res = data.get("status") == "ok"
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"  -> Success: {data} (returning {res})\n")
            return res
    except Exception as e:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"  -> Exception: {type(e).__name__}: {e}\n")
            if hasattr(e, 'reason'):
                f.write(f"     Reason: {e.reason}\n")
        if not (isinstance(e, urllib.error.URLError) and hasattr(e, 'reason') and '[WinError 10061]' in str(e.reason)):
            print(f"[LLM Health Check] connection status: {e}")
        return False



def log_debug(msg: str) -> None:
    log_file = os.path.join(BASE_DIR, "health_debug.log")
    try:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [DEBUG] {msg}\n")
    except Exception:
        pass
def _check_server_status(url: str) -> str:
    """Return 'ready', 'loading', or 'dead' status of the server."""
    import urllib.error
    log_file = os.path.join(BASE_DIR, "health_debug.log")
    try:
        # Explicitly configure urllib to not use system proxies for local requests
        proxy_support = urllib.request.ProxyHandler({})
        opener = urllib.request.build_opener(proxy_support)
        with opener.open(f"{url}/health", timeout=3) as r:
            status = r.status
            content = r.read()
            if status == 200:
                try:
                    data = json.loads(content)
                    if data.get("status") == "ok":
                        return "ready"
                except Exception:
                    pass
            return "loading"
    except urllib.error.HTTPError as e:
        # HTTP errors like 503 mean the server is running but busy/loading
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Health check HTTPError status {e.code}: server is loading\n")
        return "loading"
    except Exception as e:
        # Connection exceptions mean it's dead/not running
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Health check Exception: {type(e).__name__}: {e}\n")
        return "dead"


def ensure_server() -> bool:
    """Start the main llama-server (Gemma) if not running. Returns True if reachable."""
    global _llm_process
    ping_activity()
    
    log_debug("ensure_server() called.")
    status = _check_server_status(LLAMA_SERVER_URL)
    log_debug(f"Initial server status check: {status}")
    
    if status == "ready":
        return True
    
    with _server_start_lock:
        # Re-check status inside lock
        status = _check_server_status(LLAMA_SERVER_URL)
        if status == "dead":
            log_debug(f"Server is not alive. Checking LLAMA_SERVER_EXE at: {LLAMA_SERVER_EXE}")
            exists = os.path.exists(LLAMA_SERVER_EXE)
            log_debug(f"LLAMA_SERVER_EXE exists: {exists}")
            
            if exists:
                # Auto-detect GPU presence to decide on -ngl (GPU layers)
                if config.LLAMA_NGL is not None:
                    ngl_value = str(config.LLAMA_NGL)
                    log_debug(f"Using configured LLAMA_NGL: {ngl_value}")
                else:
                    ngl_value = "0" # Default to CPU
                    try:
                        cuda_ok = False
                        if os.name == 'nt':
                            try:
                                import ctypes
                                cuda_handle = ctypes.windll.kernel32.LoadLibraryW("nvcuda.dll")
                                if cuda_handle != 0:
                                    cuda_ok = True
                                    log_debug("nvcuda.dll load succeeded. CUDA GPU detected.")
                            except Exception as ctypes_err:
                                log_debug(f"nvcuda.dll check failed: {ctypes_err}")
                        
                        if cuda_ok:
                            ngl_value = "-1"
                            log_debug("Setting ngl=-1 (GPU) via nvcuda.dll check.")
                        else:
                            # Simple check for nvidia-smi to confirm CUDA capability
                            subprocess.run(["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                            ngl_value = "-1" # Offload everything if GPU found
                            log_debug("nvidia-smi check succeeded. Setting ngl=-1 (GPU).")
                    except (Exception, FileNotFoundError) as e:
                        log_debug(f"nvidia-smi check failed ({type(e).__name__}: {e}). Setting ngl=0 (CPU).")

                # Try to make model path relative to BASE_DIR to prevent spaces in paths crashing on Windows
                try:
                    rel_model_path = os.path.relpath(LLAMA_MODEL_PATH, BASE_DIR)
                except ValueError:
                    rel_model_path = LLAMA_MODEL_PATH
                
                try:
                    rel_mmproj_path = os.path.relpath(LLAMA_MMPROJ_PATH, BASE_DIR)
                except ValueError:
                    rel_mmproj_path = LLAMA_MMPROJ_PATH
                
                log_debug(f"Resolved model path: {rel_model_path}")
                log_debug(f"Resolved mmproj path: {rel_mmproj_path}")

                # In packaged mode, run silently without showing a black console window (CREATE_NO_WINDOW)
                # In dev mode, show the console window side-by-side (CREATE_NEW_CONSOLE)
                creation_flags = 0
                if os.name == 'nt':
                    if getattr(sys, 'frozen', False):
                        creation_flags = subprocess.CREATE_NO_WINDOW
                    else:
                        creation_flags = subprocess.CREATE_NEW_CONSOLE
                log_debug(f"creation_flags: {creation_flags}")

                # Use absolute path for executable so CreateProcess can find it reliably,
                # but keep model paths relative (resolved in BASE_DIR) to avoid spaces in paths issues.
                abs_exe_path = os.path.abspath(LLAMA_SERVER_EXE)
                
                from urllib.parse import urlparse
                parsed_url = urlparse(LLAMA_SERVER_URL)
                host = parsed_url.hostname or "127.0.0.1"
                port = str(parsed_url.port or 8080)
                
                cmd_args = [
                    abs_exe_path,
                    "-m", rel_model_path,
                    "--mmproj", rel_mmproj_path,
                    "-ngl", ngl_value,
                    "-c", "16384",
                    "--host", host,
                    "--port", port,
                    "-np", str(config.LLAMA_THREADS)
                ]
                log_debug(f"Executing command args: {cmd_args} with shell=False in cwd: {BASE_DIR}")

                # Clean environment for child process to prevent DLL conflicts (e.g. status code 0xC0000005)
                child_env = os.environ.copy()
                llama_cuda_dir = os.path.abspath(os.path.join(BASE_DIR, "llama_cuda"))
                path_entries = child_env.get("PATH", "").split(os.pathsep)
                
                if getattr(sys, 'frozen', False):
                    internal_dir = os.path.abspath(os.path.join(BASE_DIR, "_internal"))
                    meipass = getattr(sys, '_MEIPASS', '')
                    path_entries = [
                        p for p in path_entries 
                        if p and os.path.abspath(p) != internal_dir and os.path.abspath(p) != os.path.abspath(meipass)
                    ]
                
                # Prepend llama_cuda folder to prioritize its DLLs
                path_entries.insert(0, llama_cuda_dir)
                child_env["PATH"] = os.pathsep.join(path_entries)
                
                log_debug(f"Child process PATH: {child_env['PATH']}")

                log_file_path = os.path.join(BASE_DIR, "llama_server_run.log")
                
                import ctypes
                kernel32 = None
                if os.name == 'nt':
                    try:
                        kernel32 = ctypes.windll.kernel32
                        # Reset DLL directory to default to prevent child process from inheriting the PyInstaller _internal path
                        kernel32.SetDllDirectoryW(None)
                        log_debug("SetDllDirectoryW reset to None successfully before Popen")
                    except Exception as e:
                        log_debug(f"Failed to reset SetDllDirectoryW: {e}")

                try:
                    # Open the log file in write/append binary mode.
                    # Duplicated by the OS loader during Popen, then closed in Python.
                    with open(log_file_path, "wb") as log_f:
                        _llm_process = subprocess.Popen(
                            cmd_args,
                            cwd=BASE_DIR,
                            stdout=log_f,
                            stderr=subprocess.STDOUT,
                            shell=False,
                            creationflags=creation_flags,
                            close_fds=True,
                            env=child_env,
                        )
                    log_debug(f"subprocess.Popen returned process object: {_llm_process} (PID: {getattr(_llm_process, 'pid', 'unknown')})")
                except Exception as e:
                    log_debug(f"subprocess.Popen FAILED with exception: {type(e).__name__}: {e}")
                finally:
                    # Restore SetDllDirectoryW to parent's _internal folder if running in PyInstaller packaged mode
                    if kernel32 is not None:
                        try:
                            internal_dir = os.path.abspath(os.path.join(BASE_DIR, "_internal"))
                            if getattr(sys, 'frozen', False) and os.path.exists(internal_dir):
                                kernel32.SetDllDirectoryW(internal_dir)
                                log_debug(f"SetDllDirectoryW restored to {internal_dir} successfully")
                        except Exception as e:
                            log_debug(f"Failed to restore SetDllDirectoryW: {e}")

        # Wait for LLM (Increased to 120 seconds for cold starts / laptop GPUs loading large models)
        log_debug("Starting 120-second loop to wait for server port 8080...")
        log_file_path = os.path.join(BASE_DIR, "llama_server_run.log")
        for i in range(120):
            alive = _server_alive(LLAMA_SERVER_URL)
            if alive:
                log_debug(f"Server is ready after {i} seconds!")
                return True
            
            # Check if subprocess has exited early
            if _llm_process is not None:
                poll_val = _llm_process.poll()
                if poll_val is not None:
                    log_debug(f"Subprocess ai-inference-engine.exe exited early with code: {poll_val}")
                    # Read first few lines of log to debug
                    try:
                        if os.path.exists(log_file_path):
                            with open(log_file_path, "r", encoding="utf-8", errors="ignore") as f:
                                head_lines = [f.readline().strip() for _ in range(10)]
                            log_debug(f"First 10 lines of llama_server_run.log: {head_lines}")
                    except Exception as log_err:
                        log_debug(f"Failed to read exit logs: {log_err}")
                    return False
            time.sleep(1)
        log_debug("Server failed to respond within 120 seconds.")
        return False


def is_llama_server_running() -> bool:
    return _server_alive(LLAMA_SERVER_URL)


def check_llama_gpu_info() -> dict:
    """Start llama-server if needed and infer GPU layer offload from its log."""
    import re

    if not ensure_server():
        log_hint = ""
        log_file = os.path.join(BASE_DIR, "llama_server_run.log")
        if os.path.exists(log_file):
            try:
                with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
                    log_hint = f.read()[-2000:]
            except OSError:
                pass
        return {"running": False, "gpu_layers": 0, "log_tail": log_hint}

    log_file = os.path.join(BASE_DIR, "llama_server_run.log")
    log_text = ""
    if os.path.exists(log_file):
        try:
            with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
                log_text = f.read()
        except OSError:
            pass

    gpu_layers = 0
    for pattern in (
        r"offloaded\s+(\d+)\s*/\s*(\d+)\s*layers?\s*to\s*GPU",
        r"offloading\s+(\d+)\s+gpu layers?",
        r"(\d+)\s+layers? offloaded to GPU",
    ):
        m = re.search(pattern, log_text, re.IGNORECASE)
        if m:
            gpu_layers = int(m.group(1))
            break

    if gpu_layers == 0 and re.search(r"CUDA|cuBLAS|ggml-cuda|using GPU", log_text, re.IGNORECASE):
        gpu_layers = -1  # GPU active but layer count not parsed

    return {
        "running": True,
        "gpu_layers": gpu_layers,
        "log_tail": log_text[-1500:] if log_text else "",
    }


# Disable reasoning/thinking in prompt headers to avoid empty JSON responses


NO_THINK_JSON_PREFIX = "Return JSON ONLY. No talk. No thinking.\n\n"
NO_THINK_TEXT_PREFIX = "No talk. No thinking. Answer directly.\n\n"

def _wrap_messages_no_think(messages: list[dict], is_json: bool = False) -> list[dict]:
    """Inject the no-thinking instruction into the system message to ensure direct answers."""
    out = [dict(m) for m in messages]
    prefix = NO_THINK_JSON_PREFIX if is_json else NO_THINK_TEXT_PREFIX
    if out and out[0].get("role") == "system":
        existing = out[0].get("content", "")
        if isinstance(existing, str) and not existing.startswith("Output the final answer"):
            out[0]["content"] = prefix + existing
    else:
        out.insert(0, {"role": "system", "content": prefix.rstrip()})
    return out


def call_llm(
    messages: list[dict],
    max_tokens: int = 768,
    *,
    response_format: dict | None = None,
    temperature: float = 0.0,
    thinking: bool = False,
) -> str:
    """Single call to the local llama-server. 
    If thinking=False (default), it's optimized for speed/structured data.
    If thinking=True, reasoning is enabled for better analytical answers.
    """
    ping_activity()
    is_json = response_format is not None
    body_messages = _wrap_messages_no_think(messages, is_json) if not thinking else [dict(m) for m in messages]
    
    # Clean up potentially bad characters (like null bytes) that cause 400 Bad Request
    for m in body_messages:
        if isinstance(m.get("content"), str):
            m["content"] = m["content"].replace("\x00", "").replace("\ufffd", "")

    body: dict = {
        "messages": body_messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": thinking, "thinking": thinking},
    }
    # Some llama.cpp builds also accept a top-level "thinking" toggle.
    body["thinking"] = thinking
    if response_format is not None:
        body["response_format"] = response_format

    req = urllib.request.Request(
        f"{LLAMA_SERVER_URL}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            data = json.loads(r.read())
        choice = data["choices"][0]
        msg = choice.get("message") or {}
        content = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or "").strip()
        
        if reasoning:
            content = f"<thought>\n{reasoning}\n</thought>\n\n{content}"
            
        finish = choice.get("finish_reason", "")
        # If we still get an empty content + length stop, something drifted —
        # log it loudly so it's debuggable from the terminal.
        if not content and finish == "length":
            print(
                f"[LLM] empty content with finish=length (max_tokens={max_tokens}); "
                "thinking likely re-enabled or budget too small"
            )
        return content
    except urllib.error.HTTPError as e:
        error_body = e.read().decode('utf-8', errors='ignore')
        print(f"[LLM] HTTP error {e.code}: {e.reason} - {error_body}")
        return ""
    except Exception as e:
        print(f"[LLM] error: {e}")
        return ""


def ask_ai(prompt: str) -> str:
    """General AI chat interface with strict formatting rules."""
    if not ensure_server():
        return "Local model is unavailable."
    
    messages = [
        {
            "role": "system", 
            "content": "You are a helpful file management assistant. IMPORTANT: Never use ASCII tables or markdown bolding (**). Do not use special markdown characters. Always use plain text or simple bullet points (using - or *) for lists. Be concise and professional."
        },
        {"role": "user", "content": prompt}
    ]
    return call_llm(messages, max_tokens=2048, thinking=True)


# ── Helpers ───────────────────────────────────────────────────────

def _list_top_level_files(folder_path: str) -> list[str]:
    out: list[str] = []
    try:
        for entry in os.listdir(folder_path):
            full = os.path.join(folder_path, entry)
            if os.path.isfile(full):
                out.append(full)
    except OSError:
        return []
    return out


def _basename(p: str) -> str:
    return p.replace("\\", "/").rsplit("/", 1)[-1]


# ── Per-file enrichment (metadata) ────────────────────────────────

def _enrich_files(
    paths: list[str],
    extracted: dict[str, tuple[str, str]],
    *,
    progress: ProgressCallback,
    base_pct: float = 45.0,
    span_pct: float = 25.0,
) -> dict[str, dict]:
    """Run LLM-driven JSON metadata extraction on each file. Parallelized & cached."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    out: dict[str, dict] = {}
    total = len(paths)
    store = get_default_store()
    done = 0
    job_id = getattr(progress, "job_id", None) # Attempt to get job_id if we attached it

    def _worker(p: str) -> tuple[str, dict]:
        if is_job_cancelled(job_id):
            return p, {}
        text, kind = extracted.get(p, ("", "unknown"))
        try:
            st = os.stat(p)
            chash = hash_file_quick(p, st.st_size, st.st_mtime)
        except OSError:
            return p, {}

        meta = enrich_file(
            path=p,
            filename=_basename(p),
            kind=kind,
            content_snippet=text,
            content_hash=chash,
            llm_call=call_llm,
            model_id="gemma-local",
            store=store,
        )
        # Ensure we always return a flat dict of metadata fields
        if meta and "metadata" in meta:
            return p, meta["metadata"]
        return p, meta

    # Use a small pool to avoid hammering the local llama-server (which is 
    # configured for --parallel 2 in the .bat script).
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="enrich") as ex:
        fut_to_path = {ex.submit(_worker, p): p for p in paths}
        for fut in as_completed(fut_to_path):
            if is_job_cancelled(job_id):
                for f in fut_to_path:
                    f.cancel()
                break
            p, meta = fut.result()
            if meta:
                out[p] = meta
            done += 1
            progress(
                "enriching",
                base_pct + span_pct * (done / max(total, 1)),
                f"Analyzing {done}/{total} files...",
            )
    return out


# ── Full clustering pipeline (LLM-batch, no embeddings) ────────

def _categorize_with_llm(
    paths: list[str],
    metadata_by_path: dict[str, dict],
    progress: ProgressCallback,
    *,
    folder_names: list[str] | None = None,
    min_folder_size: int = 1,
    job_id: str | None = None,
) -> dict:
    """LLM batch categorization — clustering and preferred_names single path."""
    n = len(paths)
    mode = "preferred_names" if folder_names else "clustering"

    progress("categorizing", 75, f"Grouping {n} files into folders...")
    if is_job_cancelled(job_id):
        progress("cancelled", 100, "Operation cancelled by user.")
        return {"categories": {}, "unmatched": [_basename(p) for p in paths], "confidence": {}, "mode": mode, "epsilon": None}

    files_meta: list[dict] = []
    for p in paths:
        meta = metadata_by_path.get(p, {})
        files_meta.append({
            "path": p,
            "filename": _basename(p),
            "title": meta.get("title", _basename(p)),
            "domain": meta.get("domain", "other"),
            "topics": meta.get("topics", []),
            "summary": meta.get("summary", ""),
        })

    from llm_clustering import llm_categorize_files

    def _clustering_llm_call(msgs, **kwargs):
        # We disable reasoning for categorization to keep it lightning fast.
        # It uses the pre-generated summaries to make quick, accurate groupings.
        if msgs and msgs[0]["role"] == "system":
            msgs[0]["content"] = NO_THINK_JSON_PREFIX + msgs[0]["content"]
        return call_llm(msgs, thinking=False, **kwargs)

    # Get existing subdirectories to encourage reuse
    existing_dirs = [d for d in os.listdir(os.path.dirname(paths[0])) if os.path.isdir(os.path.join(os.path.dirname(paths[0]), d))]
    
    categorized = llm_categorize_files(
        files_meta,
        llm_call=_clustering_llm_call,
        folder_names=folder_names,
        existing_folders=existing_dirs,
        min_folder_size=min_folder_size,
        verbose=True,
        is_cancelled=lambda: is_job_cancelled(job_id)
    )

    if not categorized:
        progress("done", 100, "Grouping failed.")
        return {
            "categories": {},
            "unmatched": [_basename(p) for p in paths],
            "confidence": {},
            "mode": mode,
            "epsilon": None,
        }

    categories: dict[str, list[str]] = {}
    confidences: dict[str, float] = {}
    matched_paths = set()
    for folder_name, folder_paths in categorized.items():
        if not folder_paths:
            continue
        categories[folder_name] = [_basename(p) for p in folder_paths]
        confidences[folder_name] = round(min(0.99, 0.75 + 0.03 * len(folder_paths)), 3)
        matched_paths.update(folder_paths)
        
    unmatched = [_basename(p) for p in paths if p not in matched_paths]

    progress("done", 100, f"{len(categories)} folders ready.")
    return {
        "categories": categories,
        "unmatched": unmatched,
        "confidence": confidences,
        "mode": mode,
        "epsilon": None,
    }


# ── Public entry point ────────────────────────────────────────────

def analyze_folder(
    folder_path: str,
    model_type: str = "local",
    preferred_names: list[str] | None = None,
    *,
    job_id: str | None = None,
    scan_only: bool = False,
    min_folder_size: int = 1,
) -> dict:
    """Analyze a folder and propose a category layout.

    Returns:
      {
        "categories":  {folder_name: [filename, ...]},
        "unmatched":   [filename, ...],   # files left unfoldered
        "confidence":  {folder_name: float in [0, 1]},
        "mode":        "clustering" | "preferred_names",
        "epsilon":     float | None       # adaptive HDBSCAN epsilon used
      }
    """
    progress = make_progress_callback(job_id) if job_id else (lambda *_a, **_k: None)

    paths = [os.path.abspath(p) for p in _list_top_level_files(folder_path)]
    if not paths:
        progress("done", 100, "Folder is empty.")
        return {
            "categories": {},
            "unmatched": [],
            "confidence": {},
            "mode": "clustering",
            "epsilon": None,
        }

    # Speed Optimization - Skip heavy steps if everything is already understood
    store = get_default_store()
    cached_meta = {}
    all_cached = True
    
    # Pre-clean preferred names so we can use them in the skip path
    cleaned_pref = [n.strip() for n in (preferred_names or []) if isinstance(n, str) and n.strip()]

    for p in paths:
        try:
            st = os.stat(p)
            chash = hash_file_quick(p, st.st_size, st.st_mtime)
            meta = store.get_metadata(p, chash)
            if meta and meta.get("summary"):
                # Title might be in the metadata_json object or we fallback to filename
                inner_meta = meta.get("metadata", {})
                cached_meta[p] = {
                    "title": inner_meta.get("title") or _basename(p),
                    "domain": meta.get("domain", "other"),
                    "topics": inner_meta.get("topics", []),
                    "summary": meta.get("summary", ""),
                }
            else:
                all_cached = False
                break
        except:
            all_cached = False
            break
            
    if all_cached:
        if scan_only:
            print(f"[AI] Instant Skip: All {len(paths)} files already indexed.")
            progress("done", 100, "Scan and indexing complete (cached).")
            return {
                "categories": {},
                "unmatched": [_basename(p) for p in paths],
                "confidence": {},
                "mode": "scan",
                "epsilon": None,
            }
        else:
            progress("starting", 1, "Starting local model server...")
            if not ensure_server():
                raise RuntimeError("Local llama-server failed to start.")
            print(f"[AI] Instant Skip: All {len(paths)} files already indexed. Jumping to categorization.")
            progress("categorizing", 75, f"All {len(paths)} files indexed. Categorizing...")
            return _categorize_with_llm(
                paths=paths,
                metadata_by_path=cached_meta,
                progress=progress,
                folder_names=cleaned_pref if cleaned_pref else None,
                min_folder_size=min_folder_size,
                job_id=job_id,
            )

    progress("starting", 1, "Starting local model server...")
    if not ensure_server():
        raise RuntimeError("Local llama-server failed to start.")

    print(f"[AI] Analyzing folder: {folder_path} ({len(paths)} file(s))")
    progress("extracting", 5, f"Reading {len(paths)} files...")

    def _extract_progress(done: int, total: int):
        # Extraction takes us from 5% → 40%.
        pct = 5.0 + 35.0 * (done / max(total, 1))
        progress("extracting", pct, f"Reading files ({done}/{total})...")

    store = get_default_store()
    extracted = extract_many(
        paths,
        llm_call=call_llm,
        store=store,
        on_progress=_extract_progress,
        job_id=job_id,
    )
    body_lengths = [len((extracted.get(p, ("", ""))[0] or "")) for p in paths]
    print(
        f"[AI] Extraction done: avg body={sum(body_lengths)//max(len(body_lengths),1)} "
        f"chars, empty={sum(1 for b in body_lengths if b == 0)}/{len(paths)}"
    )

    # 3. Per-file LLM JSON metadata enrichment
    progress("enriching", 42, "Understanding file contents...")
    metadata_by_path = _enrich_files(
        paths, extracted,
        progress=progress, base_pct=42.0, span_pct=28.0,
    )

    # 4. Hybrid Indexing — Semantic Chunking + Embedding (Optimized Batch Mode)
    from embedding import embed_files_batch
    
    files_to_embed = []
    for p in paths:
        if is_job_cancelled(job_id):
            progress("cancelled", 100, "Operation cancelled by user.")
            return {"categories": {}, "unmatched": [], "confidence": {}, "mode": "clustering", "epsilon": None}
            
        text, _ = extracted.get(p, ("", ""))
        meta = metadata_by_path.get(p, {})
        
        # Construct context prefix
        title = meta.get("title") or _basename(p)
        domain = meta.get("domain") or "other"
        summary = meta.get("summary") or ""
        context_prefix = f"Title: {title} | Domain: {domain}\nSummary: {summary}"
        
        files_to_embed.append({
            "path": p,
            "text": text,
            "context_prefix": context_prefix
        })
        
        try:
            store.update_file_metadata(
                path=p,
                domain=meta.get("domain", "other"),
                summary=meta.get("summary", ""),
                metadata={**meta, "metadata_model": _enrich_meta_sig()},
            )
        except OSError:
            pass

    progress("indexing", 70.0, "Starting search optimization...")
    embed_files_batch(files_data=files_to_embed, store=store, job_id=job_id, progress_cb=progress)
    
    # Unload embedding model to reclaim VRAM immediately
    from embedding import unload_model
    unload_model()
    
    progress("indexing", 100.0, "Search optimization complete.")

    if is_job_cancelled(job_id):
        return {"categories": {}, "unmatched": [], "confidence": {}, "mode": "clustering", "epsilon": None}

    if scan_only:
        progress("done", 100.0, "Scan and indexing complete.")
        return {
            "categories": {},
            "unmatched": [_basename(p) for p in paths],
            "confidence": {},
            "mode": "scan",
            "epsilon": None,
        }

    # Default LLM-based categorization
    ensure_server()
    result = _categorize_with_llm(
        paths=paths,
        metadata_by_path=metadata_by_path,
        progress=progress,
        folder_names=cleaned_pref if cleaned_pref else None,
        min_folder_size=min_folder_size,
        job_id=job_id,
    )

    return result


# ── RAG (ask-database) ───────────────────────────────────────────

def ask_database(
    query: str,
    *,
    scope_prefix: str | None = None,
    top_k: int = 10,
) -> dict:
    """Run a retrieval-augmented Q&A over the indexed file library."""
    if not ensure_server():
        return {
            "answer": "Local model is unavailable; cannot answer the question.",
            "sources": [],
            "scope": scope_prefix,
        }
    from rag import answer
    result = answer(
        query,
        scope_prefix=scope_prefix,
        top_k=top_k,
    )
    result["scope"] = scope_prefix
    return result


def propose_file_names(folder_path: str, specific_paths: list[str] | None = None) -> list[dict]:
    """Analyze files and propose descriptive filenames based on AI summaries.
    If specific_paths is given, only those files are analyzed.
    """
    if not ensure_server():
        return []
    
    store = get_default_store()
    
    # Use provided paths or list top-level files in the folder
    input_paths = specific_paths if specific_paths else _list_top_level_files(folder_path)
    
    if not input_paths:
        return []

    # Separate files and directories
    file_paths = [os.path.abspath(p) for p in input_paths if os.path.isfile(p)]
    dir_paths = [os.path.abspath(p) for p in input_paths if os.path.isdir(p)]
    
    # Map to hold items to be processed by LLM
    to_process = []

    # 1. Handle Files
    if file_paths:
        summaries = store.get_summaries_map(file_paths)
        for p in file_paths:
            norm_p = p.replace("\\", "/")
            summary = summaries.get(norm_p)
            
            if not summary:
                try:
                    from extractor import extract_one
                    from enrich import enrich_file
                    
                    # Ensure we have content first
                    text, kind = extract_one(p, llm_call=call_llm, store=store)
                    if text:
                        st = os.stat(p)
                        chash = hash_file_quick(p, st.st_size, st.st_mtime)
                        enriched = enrich_file(
                            path=p,
                            filename=_basename(p),
                            kind=kind,
                            content_snippet=text,
                            content_hash=chash,
                            llm_call=call_llm,
                            store=store
                        )
                        summary = enriched.get("summary")
                except Exception as e:
                    print(f"[Rename] Enrichment failed for {p}: {e}")
            
            if summary:
                to_process.append({
                    "path": p,
                    "old_name": _basename(p),
                    "summary": summary,
                    "type": "file"
                })

    # 2. Handle Directories (Smart Folder Renaming)
    for dp in dir_paths:
        try:
            # Look at top 5 files inside the folder to understand its content
            children = _list_top_level_files(dp)[:5]
            if not children:
                continue
            
            child_summaries = store.get_summaries_map(children)
            combined_summary = " ".join([s for s in child_summaries.values() if s])
            
            if combined_summary:
                to_process.append({
                    "path": dp,
                    "old_name": _basename(dp),
                    "summary": f"This folder contains: {combined_summary[:500]}",
                    "type": "directory"
                })
        except: pass
    
    if not to_process:
        return []

    # Process in batches of 10 to keep the prompt manageable and accurate
    all_proposals = []
    batch_size = 10
    
    for i in range(0, len(to_process), batch_size):
        batch = to_process[i:i+batch_size]
        
        prompt = "Task: Act as a helpful file manager. Rename these items with natural, human-friendly, and clean English names.\n"
        prompt += "Naming Principles:\n"
        prompt += "1. ALWAYS generate the new name in English, regardless of the original language of the file or summary.\n"
        prompt += "2. Use Title Case (e.g., 'Project Details', 'Marketing Plan'). Use spaces for readability. Do NOT use underscores or hyphens.\n"
        prompt += "3. Avoid overly rigid, bureaucratic, or robotic names. Keep it simple, natural, and clear, just like a human would organize their files.\n"
        prompt += "4. Identify the main subject and document type (e.g., 'Invoice', 'Contract', 'Report', 'Receipt').\n"
        prompt += "5. Do NOT include version digits or random numbers unless critical. However, for recurring documents like Invoices, Receipts, Bills, and Statements, ALWAYS include the billing month/year or date (e.g., 'AWS Invoice May 2026') if available in the summary to help distinguish them.\n"
        prompt += "6. For FILES: Keep the extension (e.g., .pdf) exactly as is.\n"
        prompt += "7. For DIRECTORIES: Use a broad, clean, collective name in English that represents the contents.\n"
        prompt += "8. Maximum 50 characters. Be concise and natural.\n\n"
        
        for item in batch:
            type_str = "File" if item["type"] == "file" else "Directory"
            prompt += f"{type_str}: {item['old_name']}\nSummary: {item['summary']}\n\n"
        
        prompt += "Return JSON: {\"proposals\": [{\"old_name\": \"...\", \"new_name\": \"...\"}, ...]}"

        res_raw = call_llm(
            [{"role": "user", "content": prompt}],
            max_tokens=1024,
            response_format={"type": "json_object"},
            thinking=False
        )
        
        try:
            # Clean potential markdown wrapping
            if "```json" in res_raw:
                res_raw = res_raw.split("```json")[1].split("```")[0].strip()
            elif "```" in res_raw:
                res_raw = res_raw.split("```")[1].split("```")[0].strip()
                
            data = json.loads(res_raw)
            proposals = data.get("proposals", [])
            
            # Map back to paths
            name_to_path = {item["old_name"]: item["path"] for item in batch}
            for p in proposals:
                old = p.get("old_name")
                new = p.get("new_name")
                if old in name_to_path and new:
                    all_proposals.append({
                        "path": name_to_path[old],
                        "old_name": old,
                        "new_name": new
                    })
        except Exception as e:
            print(f"[Rename] Batch error: {e}")
            
    # FINAL SAFETY CHECK: Ensure extensions are preserved for files
    final_proposals = []
    for p in all_proposals:
        original_path = p["path"]
        new_name = p["new_name"]
        
        if os.path.isfile(original_path):
            _, ext = os.path.splitext(original_path)
            # If the AI forgot the extension or changed it, force the original one
            if not new_name.lower().endswith(ext.lower()):
                # Remove any accidental trailing dots the AI might have added
                new_name = new_name.rstrip(".") 
                new_name += ext
        
        p["new_name"] = new_name
        final_proposals.append(p)
            
    return final_proposals



# ── Smart Filter & Semantic Search ────────────────────────────────

def semantic_search(query: str, scope_prefix: str | None = None, top_k: int = 15) -> list[dict]:
    """Expose the hybrid search to the API."""
    from rag import search_files
    return search_files(query, top_k=top_k, scope_prefix=scope_prefix)


def parse_smart_filter(query: str) -> dict:
    """Use the 3-Layer Hybrid NLU Gateway to parse user query into a structured filter JSON."""
    query_clean = query.strip()
    if not query_clean:
        return {}

    query_lower = query_clean.lower()
    STRIP = ".,;:!?\"'()[]{}*"
    
    # ── KATMAN 1: Deterministik Özellik Çıkarımı ───────────────────
    known_extensions = {
        # documents
        "pdf": "pdf", "pdfs": "pdf", "pfd": "pdf",
        "doc": "doc", "docx": "docx",
        "txt": "txt", "txts": "txt", "text": "txt",
        "xls": "xls", "xlsx": "xlsx", "xlsxx": "xlsx", "csv": "csv",
        "ppt": "ppt", "pptx": "pptx",
        # images — including plural/typo forms
        "png": "png", "pngs": "png",
        "jpg": "jpg", "jpgs": "jpg",
        "jpeg": "jpeg", "jpegs": "jpeg",
        "gif": "gif", "gifs": "gif",
        "webp": "webp",
        # archives — including plural/typo forms
        "zip": "zip", "zips": "zip", "zipped": "zip",
        "rar": "rar", "rars": "rar",
        "7z": "7z", "tar": "tar", "gz": "gz",
        # audio — including plural/typo forms
        "mp3": "mp3", "mp3s": "mp3",
        "wav": "wav", "wavs": "wav",
        "ogg": "ogg", "flac": "flac",
        # video — including plural/typo forms
        "mp4": "mp4", "mp4s": "mp4",
        "mkv": "mkv", "mkvs": "mkv",
        "avi": "avi", "avis": "avi",
        "mov": "mov", "movs": "mov",
    }
    
    group_keywords = {
        "image": [
            "image", "images", "photo", "photos", "picture", "pictures", "pic", "pics",
            "png", "pngs", "jpg", "jpgs", "jpeg", "jpegs", "gif", "gifs", "webp",
            # common synonyms
            "snapshot", "snapshots", "screenshot", "screenshots", "graphic", "graphics",
            "thumbnail", "thumbnails", "icon", "icons", "imags",
        ],
        "document": [
            "document", "documents", "doc", "docs", "pdf", "pdfs", "txt", "text", "docx", "xls", "xlsx", "ppt", "pptx",
            "report", "reports", "spreadsheet", "spreadsheets", "presentation", "presentations", "slide", "slides",
            "form", "forms", "invoice", "invoices", "note", "notes", "letter", "letters",
            "contract", "contracts", "manual", "manuals", "guide", "guides", "summary", "summaries",
            "thesis", "paper", "papers", "article", "articles", "essay", "essays",
            "record", "records", "return", "returns"
        ],
        "video": [
            "video", "videos", "movie", "movies", "clip", "clips",
            "mp4", "mp4s", "avi", "avis", "mkv", "mkvs", "mov", "movs",
            "screencast", "screencasts", "footage", "viddo",
        ],
        "audio": [
            "audio", "audios", "music", "song", "songs", "sound", "sounds",
            "mp3", "mp3s", "wav", "wavs", "ogg", "flac",
            "track", "tracks", "recording", "recordings",
        ],
        "archive": [
            "archive", "archives",
            "zip", "zips", "zipped",
            "rar", "rars", "7z", "tar", "gz",
            "backup", "backups", "compressed", "arcive",
        ]
    }

    stop_words = {
        "pdf", "pdfs", "doc", "docs", "docx", "txt", "txts", "rtf", "odt", "md",
        "xls", "xlsx", "csv", "ppt", "pptx", "png", "jpg", "jpeg", "gif", "bmp", 
        "webp", "zip", "rar", "7z", "tar", "gz", "mp3", "wav", "mp4", "mkv", "avi", "mov",
        "image", "images", "photo", "photos", "picture", "pictures", "pic", "pics",
        "video", "videos", "movie", "movies", "clip", "clips",
        "audio", "audios", "music", "song", "songs", "sound", "sounds",
        "archive", "archives", "folder", "folders", "file", "files",
        "size", "mb", "gb", "kb", "kilobyte", "kilobytes", "megabyte", "megabytes", "gigabyte", "gigabytes",
        "large", "larger", "small", "smaller", "big", "biggest", "huge", "tiny",
        "greater", "less", "more", "than", "over", "under", "below", "above", "at least", "at most",
        "and", "or", "with", "whose", "that", "which", "the", "a", "an", "of", "in", "for", "to", "about",
        "not", "but", "except", "never", "neither", "nor", "either", "only", "word", "text", "name", "filename",
        "named", "called", "starts", "starting", "ends", "ending", "contain", "contains", "containing", "begins",
        "beginning", "begin", "have", "has", "show", "find", "get", "list", "gimme", "retrieve", "look",
        "any", "document", "documents"
    }

    # Helper function to validate and normalize outputs cleanly
    def _normalize_filter(parsed: dict) -> dict:
        min_size = parsed.get("min_size_mb")
        max_size = parsed.get("max_size_mb")
        
        if min_size is not None:
            try: min_size = float(min_size)
            except: min_size = None
        if max_size is not None:
            try: max_size = float(max_size)
            except: max_size = None
            
        name_c = parsed.get("name_contains")
        if name_c is not None:
            if isinstance(name_c, list):
                name_c = ", ".join(str(x) for x in name_c)
            else:
                name_c = str(name_c).strip()
            if not name_c or name_c.lower() == "null": name_c = None
            
        name_s = parsed.get("name_starts")
        if name_s is not None:
            if isinstance(name_s, list):
                name_s = ", ".join(str(x) for x in name_s)
            else:
                name_s = str(name_s).strip()
            if not name_s or name_s.lower() == "null": name_s = None

        ext = parsed.get("extension")
        if ext is not None:
            if isinstance(ext, list):
                ext = [str(x).strip().lower().replace(".", "") for x in ext if x]
                if not ext: ext = None
            else:
                ext = str(ext).strip().lower().replace(".", "")
                if not ext or ext.lower() == "null": ext = None
                
        ftg = parsed.get("file_type_group")
        if ftg is not None:
            ftg = str(ftg).strip().lower()
            if ftg not in ["image", "document", "video", "audio", "archive"]:
                ftg = None
                
        sem = parsed.get("semantic_query")
        if sem is not None:
            sem = str(sem).strip()
            if not sem or sem.lower() == "null": 
                sem = None
            else:
                # Remove name_contains, name_starts, and size/negation keywords to prevent redundant search
                exclude_words = set()
                if name_c: 
                    exclude_words.update(w.strip(STRIP).lower() for w in name_c.split(","))
                if name_s: 
                    exclude_words.update(w.strip(STRIP).lower() for w in name_s.split(","))
                
                words = sem.split()
                clean_words = []
                for w in words:
                    wc = w.strip(STRIP).lower()
                    if wc not in stop_words and wc not in exclude_words and not wc.isdigit():
                        clean_words.append(w.strip(STRIP))
                sem = " ".join(clean_words) if clean_words else None
            
        return {
            "name_contains": name_c,
            "name_starts": name_s,
            "extension": ext,
            "file_type_group": ftg,
            "min_size_mb": min_size,
            "max_size_mb": max_size,
            "semantic_query": sem
        }

    # ── KATMAN 2: Niyet Sınıflandırma ───────────────────────────────
    filename_keywords = [
        "named", "called", "with name", "filename", "file name",
        "starts with", "starting with", "startswith", "start with",
        "begins with", "beginning with", "begin with",  # synonyms for starts with
        "ends with", "ending with", "endswith", "end with",
        "contains", "containing", "contain", "in the name", "in name",
        "in their name", "in its name",  # possessive variants
        "with the word", "have the word", "has the word",  # 'have the word X in name'
        "whose name",  # 'whose name begins/starts with'
    ]
    size_keywords = [
        "mb", "gb", "kb", "size", "larger", "smaller", "bigger", "large", "small",
        "greater", "less", "more", "than", "at least", "at most", "over", "under", "below", "above",
        "megabyte", "megabytes", "gigabyte", "gigabytes", "kilobyte", "kilobytes",
        "between",  # handled by regex now, not LLM
    ]
    has_digit = any(c.isdigit() for c in query_lower)

    # "between" is handled deterministically — only true negation goes to LLM
    logical_keywords = ["not", "except", "never", "but", "neither", "nor"]
    has_logical = any(kw in query_lower.split() for kw in logical_keywords)

    is_hybrid_or_complex = (
        any(kw in query_lower for kw in filename_keywords) or
        (any(kw in query_lower for kw in size_keywords) and has_digit) or
        "name:" in query_lower or "name=" in query_lower or
        has_logical
    )

    if not is_hybrid_or_complex:
        # PURE SEMANTIC PATH — return the clean raw query as is to preserve search semantics
        detected_ext = None
        detected_group = None
        matched_groups = []
        words = query_lower.split()
        for w in words:
            w_clean = w.strip(".,;:!?\"'()[]{}*")
            if w_clean in known_extensions:
                detected_ext = known_extensions[w_clean]
            for group, keywords in group_keywords.items():
                if w_clean in keywords:
                    matched_groups.append(group)
                    detected_group = group
                    break

        # Conflict resolution for groups (e.g. "sound clip" or "audio clip" -> audio, "music video" -> video)
        if "audio" in matched_groups and "video" in matched_groups:
            audio_phrases = ["sound clip", "audio clip", "voice recording", "audio track", "sound recording"]
            video_phrases = ["music video", "video clip", "movie clip"]
            is_audio = any(p in query_lower or (p + "s") in query_lower for p in audio_phrases)
            is_video = any(p in query_lower or (p + "s") in query_lower for p in video_phrases)
            if is_audio:
                detected_group = "audio"
            elif is_video:
                detected_group = "video"

        return {
            **_normalize_filter({
                "name_contains": None,
                "name_starts": None,
                "extension": detected_ext,
                "file_type_group": detected_group,
                "min_size_mb": None,
                "max_size_mb": None,
                "semantic_query": query_clean
            }),
            "parsed_by": "pure_semantic"
        }

    # ── KATMAN 2.5: Deterministik Regex (LLM olmadan) ──────────────
    import re as _re

    def _scan_group_ext(q, exclude_val=None):
        """Scan query string for extension + file_type_group keywords, ignoring the name value."""
        det_ext, det_grp = None, None
        exclude_words = set()
        if exclude_val:
            exclude_words = {w.strip(STRIP).lower() for w in exclude_val.split()}
            
        matched_groups = []
        for w in q.split():
            wc = w.strip(STRIP).lower()
            if wc in exclude_words:
                continue
            if wc in known_extensions:
                det_ext = known_extensions[wc]
            for g, kws in group_keywords.items():
                if wc in kws:
                    matched_groups.append(g)
                    det_grp = g
                    break

        # Conflict resolution for groups (e.g. "sound clip" or "audio clip" -> audio, "music video" -> video)
        if "audio" in matched_groups and "video" in matched_groups:
            q_lower = q.lower()
            audio_phrases = ["sound clip", "audio clip", "voice recording", "audio track", "sound recording"]
            video_phrases = ["music video", "video clip", "movie clip"]
            is_audio = any(p in q_lower or (p + "s") in q_lower for p in audio_phrases)
            is_video = any(p in q_lower or (p + "s") in q_lower for p in video_phrases)
            if is_audio:
                det_grp = "audio"
            elif is_video:
                det_grp = "video"

        return det_ext, det_grp

    def _scan_size(q):
        """Scan full query string for size constraints supporting full spelling unit names."""
        min_mb = max_mb = None
        units_pattern = r"(mb|gb|kb|megabytes?|gigabytes?|kilobytes?|megabyts?|gigabyts?|kilobyts?)"

        def _to_mb(amt: float, unit: str) -> float:
            u = unit.lower()
            if u.startswith("g"): return amt * 1024
            if u.startswith("k"): return amt / 1024
            return amt  # mb

        # "between X unit and Y unit" — extract both bounds at once
        bm = _re.search(
            rf"\bbetween\s+(\d+(?:\.\d+)?)\s*{units_pattern}\s+and\s+(\d+(?:\.\d+)?)\s*{units_pattern}\b", q
        )
        if bm:
            min_mb = _to_mb(float(bm.group(1)), bm.group(2))
            max_mb = _to_mb(float(bm.group(3)), bm.group(4))
            return min_mb, max_mb

        # Greater/Larger patterns
        sm = (
            _re.search(rf"\b(?:larger|bigger|greater|more|laarger|largger|lager|greather)\s+(?:than\s+)?(\d+(?:\.\d+)?)\s*{units_pattern}\b", q) or
            _re.search(rf"\bat\s+le+a*s+t+\s+(\d+(?:\.\d+)?)\s*{units_pattern}\b", q) or
            _re.search(rf"\b(?:over|above|overr)\s+(\d+(?:\.\d+)?)\s*{units_pattern}\b", q)
        )
        if sm:
            min_mb = _to_mb(float(sm.group(1)), sm.group(2))
            
        # Smaller/Less patterns
        sm = (
            _re.search(rf"\b(?:smaller|less|smaler|smalier)\s+(?:than\s+)?(\d+(?:\.\d+)?)\s*{units_pattern}\b", q) or
            _re.search(rf"\bat\s+mo+s+t+\s+(\d+(?:\.\d+)?)\s*{units_pattern}\b", q) or
            _re.search(rf"\b(?:under|below)\s+(\d+(?:\.\d+)?)\s*{units_pattern}\b", q)
        )
        if sm:
            max_mb = _to_mb(float(sm.group(1)), sm.group(2))
            
        return min_mb, max_mb

    def _get_semantic(q, name_val=None):
        q_clean = q
        units_pattern = r"(?:mb|gb|kb|megabytes|gigabytes|kilobytes|megabyte|gigabyte|kilobyte)"
        # Remove size patterns
        q_clean = _re.sub(rf"\b(?:larger|bigger|greater|more)\s+(?:than\s+)?\d+(?:\.\d+)?\s*{units_pattern}\b", "", q_clean)
        q_clean = _re.sub(rf"\bat\s+least\s+\d+(?:\.\d+)?\s*{units_pattern}\b", "", q_clean)
        q_clean = _re.sub(rf"\b(?:over|above)\s+\d+(?:\.\d+)?\s*{units_pattern}\b", "", q_clean)
        q_clean = _re.sub(rf"\b(?:smaller|less)\s+(?:than\s+)?\d+(?:\.\d+)?\s*{units_pattern}\b", "", q_clean)
        q_clean = _re.sub(rf"\bat\s+most\s+\d+(?:\.\d+)?\s*{units_pattern}\b", "", q_clean)
        q_clean = _re.sub(rf"\b(?:under|below)\s+\d+(?:\.\d+)?\s*{units_pattern}\b", "", q_clean)
        
        # Remove filename patterns
        if name_val:
            q_clean = _re.sub(r"\b" + _re.escape(name_val) + r"\b", "", q_clean, flags=_re.IGNORECASE)
        q_clean = _re.sub(
            r"\b(?:named|called|with\s+name|file\s*name|starts\s*with|starting\s*with|startswith|start\s*with|ends\s*with|ending\s*with|endswith|end\s*with|contain(?:s|ing)?|in\s+the\s+name|in\s+name|with\s+the\s+word)\b",
            "", q_clean
        )
        
        # Split into words, strip punctuation, filter out stop words and digits
        words = q_clean.split()
        clean_words = []
        for w in words:
            wc = w.strip(STRIP).lower()
            if wc not in stop_words and not wc.isdigit():
                clean_words.append(w.strip(STRIP))
        return " ".join(clean_words) if clean_words else None

    # Route any query with logical keywords (negation) straight to LLM
    if not has_logical:
        # Multi-intent Naming Extraction
        name_starts = None
        m_starts = _re.search(
            r"\b(?:whose\s+name\s+)?(?:start(?:s|ing)?|begin(?:s|ning)?)\s*with\s+([^\s,]+)",
            query_lower
        )
        if m_starts:
            name_starts = m_starts.group(1).strip(STRIP)
            
        name_contains = None
        m_contains = (
            _re.search(r"\bend(?:s|ing)?\s*with\s+([^\s,]+)", query_lower) or
            _re.search(r"\b(?:named|called|with\s+name|file\s*name)\s+([^\s,]+)", query_lower) or
            _re.search(r"\bcontain(?:s|ing)?\s+(?:the\s+(?:word|text|name)\s+)?([^\s,]+)", query_lower) or
            _re.search(r"\bwith\s+the\s+word\s+(\S+)\s+in\s+(?:the\s+|their\s+)?(?:name|filename)", query_lower) or
            _re.search(r"\bha(?:ve|s)\s+the\s+word\s+(\S+)\s+in\s+(?:the\s+|their\s+)?(?:name|filename)", query_lower) or
            _re.search(r"\bthat\s+contain(?:s)?\s+(?:the\s+word\s+)?(\S+)", query_lower) or
            _re.search(r"\bname[:=](\S+)", query_lower)
        )
        if m_contains:
            val = m_contains.group(1).strip(STRIP)
            if val != name_starts:
                name_contains = val
                
        mn, mx = _scan_size(query_lower)
        
        # If at least one pattern is matched
        if name_starts or name_contains or mn is not None or mx is not None:
            exclude_list = []
            if name_starts: exclude_list.append(name_starts)
            if name_contains: exclude_list.append(name_contains)
            exclude_val = " ".join(exclude_list) if exclude_list else None
            
            ext, grp = _scan_group_ext(query_lower, exclude_val)
            
            return {
                **_normalize_filter({
                    "name_contains": name_contains,
                    "name_starts": name_starts,
                    "extension": ext,
                    "file_type_group": grp,
                    "min_size_mb": mn,
                    "max_size_mb": mx,
                    "semantic_query": _get_semantic(query_lower, exclude_val)
                }),
                "parsed_by": "regex"
            }


    # ── KATMAN 3: LLM Tabanlı Çıkarım (Hybrid/Complex Fallback) ──
    if not ensure_server():
        return {"semantic_query": query}

    prompt = f"""Task: Convert the user's file filter request into a JSON object.
User Request: "{query}"

Return JSON with these keys:
- name_contains: string (or null)
- name_starts: string (or null)
- extension: string (or null)
- file_type_group: "image" | "document" | "video" | "audio" | "archive" | null
- min_size_mb: number (or null)
- max_size_mb: number (or null)
- semantic_query: string (or null)

Rules:
1. Map the user's intent to the provided JSON keys.
2. Be flexible with plurals, synonyms, and related terms (e.g., "photos", "images", "pics" all map to `file_type_group: "image"`).
3. If they ask for a specific file type group:
   - "image": Photos, icons, graphics.
   - "document": PDF, Word, Text, Spreadsheets, Presentations, files.
   - "video": Movies, clips.
   - "audio": Music, recordings.
   - "archive": Zips, tars.
4. Distinguish between lexical filename matching (`name_contains`, `name_starts`) and semantic subject search (`semantic_query`):
   - ONLY set `name_contains` or `name_starts` if the user explicitly uses words indicating a filename text/string match (e.g., 'named', 'called', 'with name', 'containing the word/text', 'starts with', 'starting with'). Do NOT use them otherwise.
   - General search terms (e.g., 'fly', 'feather', 'marketing', 'animal') should ONLY map to `semantic_query`. Keep `name_contains` and `name_starts` as null.
   - DO NOT confuse the query starting with a word with a filename starting with a word. `name_starts` is ONLY for when the user explicitly requests files whose names start with a specific string (e.g., "files starting with A").
   - Always extract these fields even when they are part of a negated or conditional expression (e.g., "not named report" still extracts `name_contains: "report"`, "not a photo but named profile" extracts `name_contains: "profile"`).
   - `semantic_query` MUST only contain the core topic/subject of the search. It MUST NOT contain negations, logical operators, structural filename keywords, or type keywords (like "not", "but", "photo", "named", "profile"). If the query only filters by metadata (like "not a photo but named profile"), `semantic_query` MUST be null.
   - For example, "animal photos" maps to `file_type_group: "image"` and `semantic_query: "animal"`, with `name_contains: null` and `name_starts: null`.
   - "files named report" maps to `name_contains: "report"`.
5. If the query negates specific file types or extensions (e.g., "neither zip nor rar", "not a pdf", "except pngs"), the `file_type_group` should still be the category of those negated types (e.g., "archive" for zip/rar, "document" for pdf, "image" for png) if the user is filtering within that category.
6. Return ONLY valid JSON, with no explanation.
"""
    try:
        res = call_llm(
            [{"role": "user", "content": prompt}],
            max_tokens=256,
            response_format={"type": "json_object"},
            thinking=False
        )
        if "```json" in res: res = res.split("```json")[1].split("```")[0].strip()
        elif "```" in res: res = res.split("```")[1].split("```")[0].strip()
        parsed = json.loads(res)
        
        if isinstance(parsed, dict):
            # Normalization and default semantic cleanup
            if "semantic_query" not in parsed or parsed["semantic_query"] is None or str(parsed["semantic_query"]).lower() in ["", "null"]:
                words = query_clean.split()
                clean_words = []
                for w in words:
                    w_clean = w.strip(".,;:!?\"'()[]{}*").lower()
                    if w_clean not in stop_words and not w_clean.isdigit():
                        clean_words.append(w)
                parsed["semantic_query"] = " ".join(clean_words) if clean_words else None
                
            normalized = _normalize_filter(parsed)
            normalized["parsed_by"] = "llm"
            return normalized
            
        return {"semantic_query": query, "parsed_by": "fallback_error"}
    except:
        return {"semantic_query": query, "parsed_by": "fallback_error"}


# ── Diagnostics ───────────────────────────────────────────────────


def get_pipeline_status() -> dict:
    """Return status of LLM and Embedding components."""
    store = get_default_store()
    stats = store.stats()
    from embedding import is_loaded as onnx_loaded, HARRIER_MODEL_ID
    return {
        "llama_server": _server_alive(LLAMA_SERVER_URL),
        "harrier_loaded": onnx_loaded(),
        "harrier_model": f"{HARRIER_MODEL_ID} (Native ORT)",
        "indexed_files": stats.get("total_files", 0),
    }
