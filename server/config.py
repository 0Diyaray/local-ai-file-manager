import os
import sys

if getattr(sys, 'frozen', False):
    BASE_DIR = os.path.dirname(getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__))))
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_dotenv():
    candidates = [
        os.path.join(os.path.dirname(BASE_DIR), ".env"),
        os.path.join(BASE_DIR, ".env"),
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith("#"):
                            continue
                        if "=" in line:
                            k, v = line.split("=", 1)
                            k = k.strip()
                            v = v.strip().strip('"').strip("'")
                            if k and k not in os.environ:
                                os.environ[k] = v
            except Exception as e:
                print(f"[Config] Warning: Failed to load {path}: {e}")

load_dotenv()

LLAMA_SERVER_URL  = os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:8080")
_candidate_exe = os.path.join(BASE_DIR, "llama_cuda", "ai-inference-engine.exe")
if not os.path.exists(_candidate_exe):
    _alt_candidate = os.path.join(BASE_DIR, "llama_cuda", "llama-server.exe")
    if os.path.exists(_alt_candidate):
        _candidate_exe = _alt_candidate

LLAMA_SERVER_EXE  = os.environ.get("LLAMA_SERVER_EXE", _candidate_exe)
LLAMA_MODEL_PATH  = os.environ.get("LLAMA_MODEL_PATH", os.path.join(BASE_DIR, "models", "gemma-4-E2B-it-Q5_K_M.gguf"))
LLAMA_MMPROJ_PATH = os.environ.get("LLAMA_MMPROJ_PATH", os.path.join(BASE_DIR, "models", "mmproj-BF16.gguf"))
LLAMA_NGL         = os.environ.get("LLAMA_NGL", None)
LLAMA_THREADS     = os.environ.get("LLAMA_THREADS", "2")

HARRIER_MODEL_ID  = os.environ.get("HARRIER_MODEL_ID", "microsoft/harrier-oss-v1-0.6b")
HARRIER_ONNX_DIR  = os.environ.get("HARRIER_ONNX_DIR", os.path.join(BASE_DIR, "harrier_onnx"))
