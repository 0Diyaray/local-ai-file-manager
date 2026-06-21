# AI File Manager 📂✨

AI File Manager is a completely **offline, privacy-first desktop application** designed to help users intelligently search, organize, and interact with local files. By using lightweight, quantized local models for LLM categorization, visual descriptions, and semantic search, it brings state-of-the-art AI utility straight to your desktop without any data leaving your computer.

---

## 🏗️ System Architecture

The application is built on a modular four-layer architecture:

1. **Frontend (App Shell):** React, TypeScript, and Vite styled with modern CSS.
2. **Desktop Container:** Electron desktop shell wrapping the app.
3. **Backend Orchestrator:** FastAPI service in Python managing file systems, OCR, and model lifecycles.
4. **Local AI Engine:**
   - **LLM Engine:** Gemma-4-E2B quantized GGUF model via a bundled `llama.cpp` runner (`ai-inference-engine.exe`) for document summary, vision description, and batch folder categorization.
   - **Embedding Engine:** Harrier-0.6b ONNX model via native ONNX Runtime for high-performance semantic search and RAG.
   - **Database & Cache:** SQLite-backed vector store storing document metadata and cached index hashes.

---

## 🛠️ Setup & Prerequisites

Because this project uses heavy local AI models (totaling **4.3+ GB** of binaries) and GPU runtimes, these heavy assets are **not tracked in Git** to comply with GitHub file limits and protect environment configurations. Follow the setup steps below to get the project running locally:

### 1. Install Dependencies
```bash
# Clone the repository
git clone <repository-url>
cd <repository-folder>

# Install Node dependencies
npm install

# Set up Python virtual environment in server/
cd server
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cd ..
```

### 2. Download and Place Local AI Models
Create the folders if they do not exist, download the files from Hugging Face or your preferred model registry, and place them inside the target directories:

* **LLM Models (`server/models/`):**
  * LLM GGUF Model: Place `gemma-4-E2B-it-Q5_K_M.gguf` (quantized Gemma E2B model) in `server/models/`.
  * Vision CLIP Projector: Place `mmproj-BF16.gguf` in `server/models/`.
  * *Note: You can download these files from Hugging Face repositories.*
* **Embedding Model (`server/harrier_onnx/`):**
  * Place the ONNX version of `microsoft/harrier-oss-v1-0.6b` files (`model.onnx` and `tokenizer.json`) in `server/harrier_onnx/`.
  * *Note: Convert or download the ONNX model files from Hugging Face.*

### 3. Setup Llama.cpp Server & CUDA Binaries (`server/llama_cuda/`)
To enable GPU-accelerated local inference on Windows, you must place the compatible `llama-server` executable and its required CUDA runtime DLLs inside the `server/llama_cuda/` directory.

*Note: You can download these files from the official [llama.cpp Releases](https://github.com/ggerganov/llama.cpp/releases). Download a release built for Windows with CUDA support (e.g., `llama-<version>-bin-win-cuda-x64.zip`), which packages both the `llama-server.exe` and the necessary NVIDIA CUDA DLLs.*

The build script and application expect:
* `llama-server.exe` (or `ai-inference-engine.exe` / `llama-server` on non-Windows)
* `cublas64_13.dll`, `cublasLt64_13.dll`, `cudart64_13.dll` (CUDA 13.x DLLs)
* `ggml.dll`, `ggml-cuda.dll`, `llama.dll` and other runtime library dependencies.

---

## ⚙️ Configuration (`.env`)

Creating a `.env` file is **optional**. If you place your models and executables in the default folders described in the steps above, the application will run out-of-the-box using built-in default values. 

However, if you want to customize the model paths, server ports, or hardware parameters, you can do so by creating a `.env` file in the project's root directory:

Example `.env` file:
```env
# Port and address for the local llama-server backend
LLAMA_SERVER_URL=http://127.0.0.1:8080

# Paths to the llama runner executable and models
LLAMA_SERVER_EXE=server/llama_cuda/ai-inference-engine.exe
LLAMA_MODEL_PATH=server/models/gemma-4-E2B-it-Q5_K_M.gguf
LLAMA_MMPROJ_PATH=server/models/mmproj-BF16.gguf

# Number of parallel slots / threads
LLAMA_THREADS=2

# GPU Layers to offload (-1 to offload everything to GPU, 0 for CPU-only)
# If left blank, the app will auto-detect your CUDA capability on startup
LLAMA_NGL=-1

# Embedding model configurations
HARRIER_MODEL_ID=microsoft/harrier-oss-v1-0.6b
HARRIER_ONNX_DIR=server/harrier_onnx
```

---

## 🚀 Running in Development

Run both the Vite dev server and the FastAPI service concurrently inside Electron:

```bash
# Starts both frontend (port 5173) and backend service (port 8000) inside Electron shell
npm run electron:dev
```

You can also run them independently for debugging:
* Frontend Vite server: `npm run dev`
* FastAPI python server: `cd server && .venv\Scripts\activate && python main.py`

---

## 📦 Building & Packaging

To compile frontend code, bundle the Python service with PyInstaller, and build a standalone Windows executable:

```bash
# Executes build-app.ps1 script under standard PowerShell settings
npm run electron:package
```
The output build will be created under the `release/` or `release_build/` directory.

---

## 🔒 Security & Git Exclusions

To prevent developer secrets and heavy database binaries from leaking, the following paths are configured to be **strictly ignored** in Git:
* `server/llama_cuda/` (CUDA dlls and executables)
* `server/models/` & `server/harrier_onnx/` (AI model weights)
* `server/vectorstore.db` (local indexed sqlite databases)
* `.env`, `.env.local` (local keys and overrides)
* `server/*.log`, `server/*.txt` (run logs and benchmark summaries)
