const { app, BrowserWindow, shell, Menu } = require("electron");
const path = require("path");
const { spawn, exec } = require("child_process");
const http = require("http");
const fs = require("fs");

const isDev = !app.isPackaged;
let backendProc = null;

function waitForHttp(url, { timeoutMs = 25000, intervalMs = 250 } = {}) {
  const start = Date.now();
  return new Promise((resolve, reject) => {
    const tick = () => {
      const req = http.get(url, (res) => {
        res.resume();
        if (res.statusCode && res.statusCode >= 200 && res.statusCode < 500) {
          resolve();
        } else {
          retry();
        }
      });
      req.on("error", retry);
      req.setTimeout(2000, () => {
        req.destroy(new Error("timeout"));
      });
    };

    const retry = () => {
      if (Date.now() - start > timeoutMs) {
        reject(new Error(`Backend did not start in time: ${url}`));
        return;
      }
      setTimeout(tick, intervalMs);
    };

    tick();
  });
}

function startBackend() {
  if (backendProc) return backendProc;

  if (isDev) {
    // Requires Python + deps installed (your existing dev setup).
    const venvPy = path.join(__dirname, "..", "server", ".venv", "Scripts", "python.exe");
    const pythonCmd = fs.existsSync(venvPy) ? venvPy : "python";
    // Run from the `server/` folder so relative imports like `import aitools` work.

    const args = ["-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8000", "--reload"];
    backendProc = spawn(pythonCmd, args, {
      cwd: path.join(__dirname, "..", "server"),
      stdio: "inherit",
      windowsHide: true,
      env: {
        ...process.env,
        CORS_ALLOWED_ORIGINS:
          process.env.CORS_ALLOWED_ORIGINS ??
          "http://localhost:5173,http://127.0.0.1:5173,http://127.0.0.1:8000,http://localhost:8000",
      },
    });
  } else {
    // Packaged: we expect an exe copied into resources/ai-file-manager-service/ai-file-manager-service.exe
    const exePath = path.join(process.resourcesPath, "ai-file-manager-service", "ai-file-manager-service.exe");
    backendProc = spawn(exePath, [], {
      stdio: "ignore",
      windowsHide: true,
      env: {
        ...process.env,
        CORS_ALLOWED_ORIGINS: "http://127.0.0.1:8000,http://localhost:8000",
      },
    });
  }

  backendProc.on("exit", () => {
    backendProc = null;
  });

  return backendProc;
}

function createMainWindow() {
  const iconPath = isDev
    ? path.join(__dirname, "..", "public", "logo.png")
    : path.join(__dirname, "..", "dist", "logo.png");

  const win = new BrowserWindow({
    width: 1200,
    height: 800,
    minWidth: 800,
    minHeight: 600,
    backgroundColor: "#ffffff",
    icon: iconPath,
    titleBarStyle: "hidden",
    titleBarOverlay: {
      color: "rgba(0, 0, 0, 0)",
      symbolColor: "#0f172a",
      height: 48,
    },
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  if (isDev) {
    win.loadURL("http://127.0.0.1:5173");
    win.webContents.openDevTools({ mode: "detach" });
  } else {
    // In production, the FastAPI backend serves the built frontend (same origin).
    win.loadURL("http://127.0.0.1:8000");
  }

  win.webContents.setWindowOpenHandler(({ url }) => {
    // Open external links in the default browser.
    shell.openExternal(url);
    return { action: "deny" };
  });

  return win;
}

app.whenReady().then(async () => {
  Menu.setApplicationMenu(null);
  startBackend();

  // Wait until backend responds (avoids blank window on cold start).
  await waitForHttp("http://127.0.0.1:8000/api/user-home").catch(() => { });

  createMainWindow();
  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) createMainWindow();
  });
});

app.on("window-all-closed", () => {
  if (backendProc && !backendProc.killed) {
    if (process.platform === "win32") {
      exec(`taskkill /F /T /PID ${backendProc.pid}`, (err) => {
        // Continue even if there is an error
      });
    } else {
      backendProc.kill();
    }
  }

  // Clean up ai-inference-engine that might remain suspended in the background
  if (process.platform === "win32") {
    exec("taskkill /F /IM ai-inference-engine.exe /T", (err) => {
      // Continue even if there is an error (e.g. if it's already closed)
    });
  }

  if (process.platform !== "darwin") app.quit();
});

