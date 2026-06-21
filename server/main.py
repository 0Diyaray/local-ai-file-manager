"""main.py – FastAPI server exposing file system and AI management endpoints."""

import os
import re
import string
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

# Redirect stdout/stderr to devnull if they are None (prevents crash in windowed PyInstaller mode)
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")


from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from aitools import (
    analyze_folder,
    ask_database,
    ask_ai,
    cancel_job,
    clear_progress,
    get_pipeline_status,
    get_progress,
    propose_file_names,
)
from vectorstore import get_default_store

app = FastAPI()
store = get_default_store()


# CORS: ``allow_origins=["*"]`` together with ``allow_credentials=True`` is rejected by browsers
# (per spec) and would also let any random web page issue file deletes against the local server.
# Default allowlist covers the Vite dev server; override with the CORS_ALLOWED_ORIGINS env var
# (comma-separated) for packaged builds or different ports.
_default_origins = "http://localhost:5173,http://127.0.0.1:5173,tauri://localhost"
_cors_origins = [
    o.strip()
    for o in os.environ.get("CORS_ALLOWED_ORIGINS", _default_origins).split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request Models ───────────────────────────────────────────────

class DeleteRequest(BaseModel):
    paths: list[str]

class MoveRequest(BaseModel):
    sources: list[str]
    destination: str

class RenameRequest(BaseModel):
    path: str
    new_name: str

class CreateFolderRequest(BaseModel):
    path: str
    name: str

class OpenRequest(BaseModel):
    path: str
    page: int | None = None

class AIRequest(BaseModel):
    prompt: str
    ai_model: str = "gemini"

class OrganizeRequest(BaseModel):
    path: str
    ai_model: str = "local"
    preferred_names: list[str] = []
    scan_only: bool = False
    min_folder_size: int = 1
    # Optional: callers can supply their own job_id so they can begin polling
    # /progress before the analyze response returns. If absent we generate one.
    job_id: str | None = None

class ExecuteOrganizeRequest(BaseModel):
    path: str
    categories: dict[str, list[str]]

class AskDatabaseRequest(BaseModel):
    query: str
    # Optional folder prefix. If provided, only files under this path will be
    # searched. If omitted, the whole indexed library is used.
    scope_path: str | None = None
    top_k: int = 6

class SearchRequest(BaseModel):
    query: str
    scope_path: str | None = None
    top_k: int = 20

# ── Helpers ──────────────────────────────────────────────────────

def get_file_info(filepath: str) -> dict | None:
    """Return a metadata dict for a file or directory, or None on access error."""
    try:
        st = os.stat(filepath)
        return {
            "name": os.path.basename(filepath),
            "path": filepath.replace("\\", "/"),
            "is_directory": os.path.isdir(filepath),
            "size": st.st_size if not os.path.isdir(filepath) else 0,
            "modified": st.st_mtime,
        }
    except (PermissionError, OSError):
        return None


def get_windows_drives() -> list[dict]:
    """Return a list of available Windows drive letters as file-info-style dicts."""
    drives = []
    for letter in string.ascii_uppercase:
        drive = f"{letter}:\\"
        if os.path.exists(drive):
            drives.append({
                "name": f"{letter}:",
                "path": f"{letter}:/",
                "is_directory": True,
                "size": 0,
                "modified": 0,
            })
    return drives


def open_path_natively(path: str, page: int | None = None) -> None:
    """Open a file or folder using the default OS application."""
    if os.name == "nt":
        if page and path.lower().endswith(".pdf"):
            file_url = f"file:///{os.path.abspath(path).replace('\\', '/')}#page={page}"
            # Bypass ShellExecute hash-stripping by launching browser executable directly via command line
            try:
                # First try Microsoft Edge (always installed on Windows)
                subprocess.Popen(f'cmd /c start msedge "{file_url}"', shell=True, creationflags=subprocess.CREATE_NO_WINDOW)
            except Exception:
                try:
                    # Fallback to Google Chrome
                    subprocess.Popen(f'cmd /c start chrome "{file_url}"', shell=True, creationflags=subprocess.CREATE_NO_WINDOW)
                except Exception:
                    # Hard fallback
                    os.startfile(file_url)
        else:
            os.startfile(path)
    elif sys.platform == "darwin":
        if page and path.lower().endswith(".pdf"):
            file_url = f"file:///{os.path.abspath(path).replace('\\', '/')}#page={page}"
            subprocess.run(["open", file_url], check=True)
        else:
            subprocess.run(["open", path], check=True)
    else:
        subprocess.run(["xdg-open", path], check=True)

# ── Endpoints ────────────────────────────────────────────────────

@app.get("/api/user-home")
def get_user_home():
    """Return the current user's home directory path."""
    home = str(Path.home()).replace("\\", "/")
    return {"home": home}




@app.get("/api/files")
def list_files(path: str = ""):
    """
    List the contents of a directory.
    If path is empty, return available drives on Windows or '/' on Unix.
    """
    if not path:
        if os.name == "nt":
            return {"path": "", "items": get_windows_drives()}
        path = "/"

    normalized = os.path.normpath(path)

    if not os.path.exists(normalized):
        raise HTTPException(status_code=404, detail="Path not found")
    if not os.path.isdir(normalized):
        raise HTTPException(status_code=400, detail="Path is not a directory")

    try:
        items = [
            info
            for entry in os.scandir(normalized)
            if (info := get_file_info(entry.path)) is not None
        ]
    except PermissionError:
        raise HTTPException(status_code=403, detail="Permission denied")

    # Sort: directories first, then alphabetically by name
    items.sort(key=lambda x: (not x["is_directory"], x["name"].lower()))

    return {"path": normalized.replace("\\", "/"), "items": items}





@app.post("/api/files/delete")
def delete_files(req: DeleteRequest):
    """Delete one or more files or directories."""
    deleted: list[str] = []
    errors: list[dict] = []

    for raw_path in req.paths:
        normalized = os.path.normpath(raw_path)
        try:
            if not os.path.exists(normalized):
                errors.append({"path": raw_path, "error": "Not found"})
                continue
            if os.path.isdir(normalized):
                shutil.rmtree(normalized)
                store.delete_path(raw_path, is_dir=True)
            else:
                os.remove(normalized)
                store.delete_path(raw_path, is_dir=False)
            deleted.append(raw_path)
        except PermissionError:
            errors.append({"path": raw_path, "error": "Permission denied"})
        except Exception as e:
            errors.append({"path": raw_path, "error": str(e)})

    return {"deleted": deleted, "errors": errors}


@app.post("/api/files/move")
def move_files(req: MoveRequest):
    """Move one or more files or directories into a destination directory."""
    dest = os.path.normpath(req.destination)

    if not os.path.isdir(dest):
        raise HTTPException(status_code=400, detail="Destination is not a valid directory")

    moved: list[dict] = []
    errors: list[dict] = []

    for src in req.sources:
        src_norm = os.path.normpath(src)
        try:
            if not os.path.exists(src_norm):
                errors.append({"path": src, "error": "Not found"})
                continue
            name = os.path.basename(src_norm)
            target = os.path.join(dest, name)
            if os.path.exists(target):
                errors.append({"path": src, "error": f"'{name}' already exists in destination"})
                continue
            is_dir = os.path.isdir(src_norm)
            shutil.move(src_norm, target)
            store.move_path(src, target.replace("\\", "/"), is_dir=is_dir)
            moved.append({"from": src, "to": target.replace("\\", "/")})
        except PermissionError:
            errors.append({"path": src, "error": "Permission denied"})
        except Exception as e:
            errors.append({"path": src, "error": str(e)})

    return {"moved": moved, "errors": errors}


@app.post("/api/files/rename")
def rename_file(req: RenameRequest):
    """Rename a single file or directory."""
    normalized = os.path.normpath(req.path)

    if not os.path.exists(normalized):
        raise HTTPException(status_code=404, detail="Path not found")

    parent = os.path.dirname(normalized)
    new_path = os.path.join(parent, req.new_name)

    if os.path.exists(new_path):
        raise HTTPException(status_code=400, detail="A file with that name already exists")

    try:
        is_dir = os.path.isdir(normalized)
        os.rename(normalized, new_path)
        store.move_path(req.path, new_path.replace("\\", "/"), is_dir=is_dir)
    except PermissionError:
        raise HTTPException(status_code=403, detail="Permission denied")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {"old_path": req.path, "new_path": new_path.replace("\\", "/")}


class RenameProposal(BaseModel):
    path: str
    old_name: str
    new_name: str

class ExecuteRenameRequest(BaseModel):
    proposals: list[RenameProposal]

class ProposeRenameRequest(BaseModel):
    path: str
    paths: list[str] | None = None

@app.post("/api/ai/rename/propose")
def rename_propose(req: ProposeRenameRequest):
    """Generate a list of proposed renames for files in a directory or a specific list."""
    normalized = os.path.normpath(req.path)
    # If paths are provided, use them. Otherwise use the directory.
    return {"proposals": propose_file_names(normalized, req.paths)}

@app.post("/api/ai/rename/execute")
def rename_execute(req: ExecuteRenameRequest):
    """Execute the approved renames."""
    results = []
    errors = []
    
    for p in req.proposals:
        old_path = os.path.normpath(p.path)
        if not os.path.exists(old_path):
            errors.append({"path": p.path, "error": "Item not found"})
            continue
            
        dir_name = os.path.dirname(old_path)
        new_path = os.path.join(dir_name, p.new_name)
        
        # Resolve filename collisions by adding (2), (3), etc.
        if os.path.exists(new_path) and old_path.lower() != new_path.lower():
            stem, ext = os.path.splitext(p.new_name)
            n = 2
            resolved_name = p.new_name
            while os.path.exists(new_path):
                resolved_name = f"{stem} ({n}){ext}"
                new_path = os.path.join(dir_name, resolved_name)
                n += 1
            final_name = resolved_name
        else:
            final_name = p.new_name
            
        try:
            is_dir = os.path.isdir(old_path)
            os.rename(old_path, new_path)
            # Update the vectorstore
            store.move_path(old_path, new_path.replace("\\", "/"), is_dir=is_dir)
            results.append({"from": p.old_name, "to": final_name})
        except Exception as e:
            errors.append({"path": p.path, "error": str(e)})
            
    return {"results": results, "errors": errors}


@app.post("/api/files/create-folder")
def create_folder(req: CreateFolderRequest):
    """Create a new folder inside a specified parent directory."""
    parent = os.path.normpath(req.path)

    if not os.path.isdir(parent):
        raise HTTPException(status_code=400, detail="Parent path is not a valid directory")

    folder_path = os.path.join(parent, req.name)

    if os.path.exists(folder_path):
        raise HTTPException(status_code=400, detail="A folder with that name already exists")

    try:
        os.makedirs(folder_path)
    except PermissionError:
        raise HTTPException(status_code=403, detail="Permission denied")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {"path": folder_path.replace("\\", "/")}


@app.post("/api/files/open")
def open_file(req: OpenRequest):
    """Open a file or folder using the native OS application."""
    normalized = os.path.normpath(req.path)

    if not os.path.exists(normalized):
        raise HTTPException(status_code=404, detail="Path not found")

    try:
        open_path_natively(normalized, req.page)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not open file: {e}")

    return {"status": "opened"}


@app.post("/api/ai/ask")
def ask_ai_endpoint(req: AIRequest):
    """Forward a prompt to the AI assistant and return its response."""
    result = ask_ai(req.prompt)
    return {"response": result}


@app.get("/api/ai/status")
def get_ai_status():
    """Return whether the local llama-server is responding."""
    status = get_pipeline_status()
    # Keep the legacy field for older clients; expose richer info too.
    return {
        "local_model_loaded": status["llama_server"],
        "harrier_loaded": status["harrier_loaded"],
        "harrier_model": status["harrier_model"],
        "indexed_files": status.get("indexed_files", 0),
    }


@app.get("/api/ai/gpu-check")
def gpu_check():
    """Load AI models and report whether each is using GPU acceleration."""
    from embedding import get_device_info
    from aitools import check_llama_gpu_info

    embed = get_device_info()
    llama = check_llama_gpu_info()
    ok = (
        embed.get("loaded")
        and embed.get("provider") == "GPU (CUDA)"
        and llama.get("running")
        and llama.get("gpu_layers", 0) != 0
    )
    return {
        "ok": ok,
        "embedding": embed,
        "llama": llama,
    }


@app.post("/api/ai/debug/clear-database")
def debug_clear_database():
    """Diagnostic endpoint to wipe the local cache (testing only)."""
    from vectorstore import get_default_store
    store = get_default_store()
    try:
        store.clear_all()
        return {"status": "success", "message": "Database cleared."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ai/ask-database")
def ask_database_endpoint(req: AskDatabaseRequest):
    """Run a RAG query across every previously-indexed file.

    Response:
      {
        "answer":  "<plain-language reply>",
        "sources": [{"rank", "path", "score", "title", "domain"}, ...],
        "scope":   "<scope path or null>"
      }
    """
    query = (req.query or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query is required")
    scope = None
    if req.scope_path:
        scope = os.path.normpath(req.scope_path).replace("\\", "/")
    try:
        result = ask_database(query, scope_prefix=scope, top_k=max(1, min(20, req.top_k)))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database query failed: {e}")
    return result



class SmartFilterRequest(BaseModel):
    query: str
    scope_path: str = ""


@app.post("/api/ai/smart-filter")
def smart_filter_endpoint(req: SmartFilterRequest):
    """
    Parse a natural language query and apply multi-layered filtering (SQL + Semantic).
    """
    from aitools import parse_smart_filter, semantic_search
    query = req.query.strip()
    if not query:
        return {"results": []}

    # 1. Parse intent
    filters = parse_smart_filter(query)
    
    # 2. Get files in scope
    scope = None
    if req.scope_path:
        scope = os.path.normpath(req.scope_path).replace("\\", "/")
    
    # 3. Apply SQL-style filters manually on the current folder list (for simplicity)
    # or better: we could do it in the DB, but to keep it 'short and simple' for UI 
    # we can combine with semantic search results.
    
    semantic_results = []
    if filters.get("semantic_query"):
        semantic_results = semantic_search(filters["semantic_query"], scope_prefix=scope, top_k=50)

    # We return the filters and the semantic hits so the frontend can do the final 'simple' filtering
    return {
        "filters": filters,
        "semantic_results": semantic_results
    }


@app.post("/api/ai/search")

def search_endpoint(req: SearchRequest):
    """
    Perform a live hybrid (keyword + semantic) search across indexed files.
    Returns a deduplicated list of matching files with relevance scores.
    """
    from aitools import semantic_search
    query = (req.query or "").strip()
    if not query:
        return {"results": []}
        
    scope = None
    if req.scope_path:
        scope = os.path.normpath(req.scope_path).replace("\\", "/")
        
    try:
        results = semantic_search(query, scope_prefix=scope, top_k=req.top_k)
        return {"results": results}
    except Exception as e:
        print(f"[Search] Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


_job_results: dict[str, dict] = {}
_job_results_lock = threading.Lock()

def _run_analyze_task(folder_path: str, ai_model: str, preferred_names: list[str], job_id: str, scan_only: bool = False, min_folder_size: int = 1):
    try:
        result = analyze_folder(
            folder_path,
            ai_model,
            preferred_names=preferred_names,
            job_id=job_id,
            scan_only=scan_only,
            min_folder_size=min_folder_size,
        )
        with _job_results_lock:
            _job_results[job_id] = result
    except Exception as e:
        with _job_results_lock:
            _job_results[job_id] = {"error": str(e)}

@app.post("/api/ai/organize-folder/analyze")
def organize_analyze(req: OrganizeRequest, background_tasks: BackgroundTasks):
    """Start a folder analysis in the background and return a job_id immediately."""
    normalized = os.path.normpath(req.path)
    if not os.path.isdir(normalized):
        raise HTTPException(status_code=404, detail="Directory not found")

    job_id = req.job_id or uuid.uuid4().hex
    # Ensure any previous results/progress for this ID are cleared
    clear_progress(job_id)
    with _job_results_lock:
        _job_results.pop(job_id, None)

    background_tasks.add_task(
        _run_analyze_task,
        normalized,
        req.ai_model,
        req.preferred_names,
        job_id,
        req.scan_only,
        req.min_folder_size
    )

    return {"job_id": job_id, "status": "started"}

@app.get("/api/ai/organize-folder/result")
def organize_result(job_id: str):
    """Fetch the final result of a completed analysis job."""
    with _job_results_lock:
        if job_id in _job_results:
            res = _job_results.pop(job_id)
            if "error" in res:
                raise HTTPException(status_code=500, detail=res["error"])
            return res
    raise HTTPException(status_code=404, detail="Result not ready or job not found")


@app.get("/api/ai/organize-folder/progress")
def organize_progress(job_id: str):
    """Poll progress for an in-flight analyze job.

    Returns the latest stage / percent / message snapshot, or 404 if the job
    has been cleaned up already.
    """
    snap = get_progress(job_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="Unknown or expired job")
    return snap


@app.post("/api/ai/organize-folder/cancel")
def organize_cancel(job_id: str):
    """Cancel an in-flight analyze job."""
    cancel_job(job_id)
    return {"status": "success", "message": "Job cancellation signal sent."}


@app.post("/api/ai/organize-folder/execute")
def organize_execute(req: ExecuteOrganizeRequest):
    """Create subfolders and move files according to the approved category plan."""
    base_path = os.path.normpath(req.path)

    if not os.path.isdir(base_path):
        raise HTTPException(status_code=404, detail="Directory not found")

    moved_count = 0
    errors: list[dict] = []
    try:
        for folder_name, filenames in req.categories.items():
            # Strict sanitization: remove path traversal (..), slashes, and illegal Windows chars
            safe_name = re.sub(r'[\\/.:*?"<>|]', '', folder_name).strip()
            if not safe_name:
                safe_name = "Uncategorized"
            
            folder_path = os.path.join(base_path, safe_name)
            os.makedirs(folder_path, exist_ok=True)

            for filename in filenames:
                src = os.path.join(base_path, filename)
                dst = os.path.join(folder_path, filename)
                try:
                    if not os.path.isfile(src):
                        errors.append({"file": filename, "error": "Not found"})
                        continue
                    if os.path.exists(dst):
                        # Preserve the user's data — never overwrite silently.
                        stem, ext = os.path.splitext(filename)
                        n = 2
                        while os.path.exists(dst):
                            dst = os.path.join(folder_path, f"{stem} ({n}){ext}")
                            n += 1
                    shutil.move(src, dst)
                    # Update the path in vectorstore so the stars don't disappear
                    store.move_path(src, dst.replace("\\", "/"), is_dir=False)
                    moved_count += 1
                except Exception as e:
                    errors.append({"file": filename, "error": str(e)})
    except PermissionError:
        raise HTTPException(status_code=403, detail="Permission denied")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Move failed: {e}")

    return {"status": "success", "moved": moved_count, "errors": errors}


# If a Vite build exists, serve it as the app shell.
# This lets Electron load `http://127.0.0.1:8000` in production (same-origin).
_dist_dir = (Path(__file__).resolve().parents[1] / "dist")
if _dist_dir.exists():
    app.mount("/", StaticFiles(directory=str(_dist_dir), html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    import sys
    port = 8000
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except ValueError:
            pass
    uvicorn.run(app, host="127.0.0.1", port=port)
