"""Verify packaged or dev backend: Harrier embedding + llama-server on GPU."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(ROOT)
BACKEND_EXE = os.path.join(ROOT, "dist", "ai-file-manager-service", "ai-file-manager-service.exe")
BACKEND_CWD = os.path.join(ROOT, "dist", "ai-file-manager-service")
BASE_URL = "http://127.0.0.1:8000/api"


def _http_get(path: str, timeout: float = 10.0) -> dict:
    req = urllib.request.Request(f"{BASE_URL}{path}", method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_for_backend(timeout_sec: float = 60.0) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            _http_get("/user-home", timeout=3.0)
            return True
        except Exception:
            time.sleep(0.5)
    return False


def _kill_port_8000() -> None:
    if os.name != "nt":
        return
    try:
        out = subprocess.check_output(
            ["netstat", "-ano"],
            text=True,
            errors="ignore",
        )
        pids = set()
        for line in out.splitlines():
            if ":8000" in line and "LISTENING" in line:
                parts = line.split()
                if parts:
                    pids.add(parts[-1])
        for pid in pids:
            if pid.isdigit() and pid != "0":
                subprocess.run(
                    ["taskkill", "/F", "/PID", pid],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
    except Exception:
        pass


def verify_via_http(llama_timeout: float = 180.0) -> dict:
    """Call /api/ai/gpu-check on a running backend."""
    if not _wait_for_backend(30.0):
        raise RuntimeError("Backend did not respond on :8000")

    # gpu-check loads embedding and starts llama-server — allow long cold start.
    req = urllib.request.Request(f"{BASE_URL}/ai/gpu-check", method="GET")
    with urllib.request.urlopen(req, timeout=llama_timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_packaged_backend_test() -> int:
    if not os.path.isfile(BACKEND_EXE):
        print(f"FAIL: ai-file-manager-service.exe not found at {BACKEND_EXE}")
        return 1

    _kill_port_8000()
    time.sleep(1)

    log_path = os.path.join(BACKEND_CWD, "verify_backend_stdout.log")
    print(f"Starting packaged backend: {BACKEND_EXE}")
    with open(log_path, "w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            [BACKEND_EXE],
            cwd=BACKEND_CWD,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            env={
                **os.environ,
                "CORS_ALLOWED_ORIGINS": "http://127.0.0.1:8000,http://localhost:8000",
            },
        )

    try:
        result = verify_via_http(llama_timeout=180.0)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        _kill_port_8000()

    print(json.dumps(result, indent=2))

    embed_ok = (
        result.get("embedding", {}).get("loaded")
        and result.get("embedding", {}).get("provider") == "GPU (CUDA)"
    )
    llama = result.get("llama", {})
    llama_ok = llama.get("running") and llama.get("gpu_layers", 0) != 0

    print()
    print(f"Harrier embedding (ONNX): {'PASS - GPU (CUDA)' if embed_ok else 'FAIL'}")
    print(
        f"llama-server (Gemma):     "
        f"{'PASS - GPU layers ' + str(llama.get('gpu_layers')) if llama_ok else 'FAIL'}"
    )
    print(f"Backend stdout log: {log_path}")

    if embed_ok and llama_ok:
        print("\nALL GPU CHECKS PASSED")
        return 0
    print("\nGPU CHECKS FAILED")
    return 1


def run_dev_backend_test() -> int:
    """Assume uvicorn already running on :8000."""
    try:
        result = verify_via_http(llama_timeout=180.0)
    except urllib.error.URLError as e:
        print(f"FAIL: backend not reachable on :8000 ({e})")
        return 1

    print(json.dumps(result, indent=2))
    embed_ok = (
        result.get("embedding", {}).get("loaded")
        and result.get("embedding", {}).get("provider") == "GPU (CUDA)"
    )
    llama = result.get("llama", {})
    llama_ok = llama.get("running") and llama.get("gpu_layers", 0) != 0
    print(f"\nHarrier: {'PASS' if embed_ok else 'FAIL'} | llama: {'PASS' if llama_ok else 'FAIL'}")
    return 0 if (embed_ok and llama_ok) else 1


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "packaged"
    if mode == "dev":
        raise SystemExit(run_dev_backend_test())
    raise SystemExit(run_packaged_backend_test())
