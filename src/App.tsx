import { useState, useEffect, useCallback, useRef } from "react";
import Sidebar from "./components/Sidebar";
import Breadcrumb from "./components/Breadcrumb";
import FileList from "./components/FileList";
import Toolbar from "./components/Toolbar";
import DeleteModal from "./components/DeleteModal";
import MoveModal from "./components/MoveModal";
import RenameModal from "./components/RenameModal";
import CreateFolderModal from "./components/CreateFolderModal";
import AITab from "./components/AITab";
import AIRenameModal from "./components/AIRenameModal";
import OrganizeModal, { type OrganizeWizardPhase } from "./components/OrganizeModal";
import {
  listFiles,
  deleteFiles,
  moveFiles,
  renameFile,
  createFolder,
  openFile,
  analyzeFolder,
  executeFolderOrganize,
  getOrganizeProgress,
  getOrganizeResult,
  cancelOrganize,
  clearDatabase,
} from "./services/api";
import { useSmartFilter } from "./hooks/useSmartFilter";
import type {
  FileItem,
  OrganizeMode,
  OrganizeProgress,
} from "./types";

/** Generate a short job id for analyze→progress correlation. */
function makeJobId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID().replace(/-/g, "");
  }
  return Math.random().toString(36).slice(2) + Date.now().toString(36);
}

/** Narrow an unknown caught value into a human-readable error message. */
function errMessage(err: unknown, fallback: string): string {
  if (err instanceof Error) return err.message || fallback;
  if (typeof err === "string") return err;
  return fallback;
}

// ── Modal State Shape ────────────────────────────────────────────

interface ModalState {
  delete: boolean;
  move: boolean;
  rename: boolean;
  createFolder: boolean;
  aiTab: boolean;
  aiRename: boolean;
}

const INITIAL_MODALS: ModalState = {
  delete: false,
  move: false,
  rename: false,
  createFolder: false,
  aiTab: false,
  aiRename: false,
};

// ── Component ────────────────────────────────────────────────────

function App() {
  // File browser state
  const [currentPath, setCurrentPath] = useState<string>("");
  const [items, setItems] = useState<FileItem[]>([]);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // All modal visibility flags in a single object
  const [modals, setModals] = useState<ModalState>(INITIAL_MODALS);

  // AI / organize state
  const [organizeDraft, setOrganizeDraft] = useState<Record<string, string[]>>({});
  const [organizeUnmatched, setOrganizeUnmatched] = useState<string[]>([]);
  const [organizeConfidence, setOrganizeConfidence] = useState<Record<string, number>>({});
  const [organizeProgress, setOrganizeProgress] = useState<OrganizeProgress | null>(null);
  const [organizeModalOpen, setOrganizeModalOpen] = useState(false);
  const [organizePhase, setOrganizePhase] = useState<OrganizeWizardPhase>("intro");
  const organizeAbortRef = useRef<AbortController | null>(null);
  const organizeJobIdRef = useRef<string | null>(null);
  const organizeDraftRef = useRef(organizeDraft);
  const organizeProgressTimerRef = useRef<number | null>(null);
  const [organizePreferredNamesInput, setOrganizePreferredNamesInput] = useState<string>("");
  const [organizeMinSize, setOrganizeMinSize] = useState<number>(3);
  const [organizeMode, setOrganizeMode] = useState<OrganizeMode>("clustering");

  // ── Smart Filter Hook ──────────────────────────────────────────
  const {
    filterQuery,
    setFilterQuery,
    smartFilteredItems,
    isSmartFiltering,
    activeFilters,
    removeActiveFilter
  } = useSmartFilter(items, currentPath);

  // Clear selection when the smart filter query or active filters change to avoid selecting hidden/invisible items
  useEffect(() => {
    setSelected(new Set());
  }, [filterQuery, activeFilters]);

  useEffect(() => {
    organizeDraftRef.current = organizeDraft;
  }, [organizeDraft]);
  const stopProgressPolling = useCallback(() => {
    if (organizeProgressTimerRef.current !== null) {
      window.clearInterval(organizeProgressTimerRef.current);
      organizeProgressTimerRef.current = null;
    }
  }, []);

  useEffect(() => () => stopProgressPolling(), [stopProgressPolling]);

  // ── Modal helpers ──────────────────────────────────────────────

  /** Open a single modal panel by key. */
  const openModal = (key: keyof ModalState) =>
    setModals((prev) => ({ ...prev, [key]: true }));

  /** Close a single modal panel by key. */
  const closeModal = (key: keyof ModalState) =>
    setModals((prev) => ({ ...prev, [key]: false }));

  /** Append a system log entry to the AI activity feed (Disabled). */
  const logAI = (content: string) => {
    // Activity logging disabled as per user request
    console.log(`[AI Log]: ${content}`);
  };

  // ── File Loading ───────────────────────────────────────────────

  const loadFiles = useCallback(async (path: string) => {
    setLoading(true);
    setError(null);
    try {
      const res = await listFiles(path);
      setItems(res.items);
      setCurrentPath(res.path);
      setSelected(new Set());
    } catch (err: unknown) {
      setError(errMessage(err, "Failed to load files"));
    } finally {
      setLoading(false);
    }
  }, []);

  // Load files whenever the current path changes.
  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    listFiles(currentPath)
      .then((res) => {
        if (cancelled) return;
        setItems(res.items);
        setCurrentPath(res.path);
        setSelected(new Set());
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(errMessage(err, "Failed to load files"));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [currentPath]);

  // Deselect all items when Escape is pressed
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setSelected(new Set());
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, []);

  // ── Selection ──────────────────────────────────────────────────

  /** Toggle selection of an item; supports multi-select via Ctrl/Cmd. */
  const handleSelect = (path: string, multi: boolean) => {
    setSelected((prev) => {
      const next = new Set(multi ? prev : []);
      if (next.has(path)) {
        next.delete(path);
      } else {
        next.add(path);
      }
      return next;
    });
  };

  /** Select or deselect all items in the current view. */
  const handleSelectAll = () => {
    const visibleItems = smartFilteredItems || items;
    const allVisibleSelected = visibleItems.length > 0 && visibleItems.every(i => selected.has(i.path));
    if (allVisibleSelected) {
      setSelected(new Set());
    } else {
      setSelected(new Set(visibleItems.map((i) => i.path)));
    }
  };

  // ── File Operations ────────────────────────────────────────────

  /** Navigate into a directory or open a file natively. */
  const handleOpen = async (item: FileItem) => {
    if (item.is_directory) {
      setCurrentPath(item.path);
    } else {
      try {
        await openFile(item.path);
      } catch (err: unknown) {
        alert(`Could not open file: ${errMessage(err, "unknown error")}`);
      }
    }
  };

  /** Delete all selected files/folders and refresh the view. */
  const handleDelete = async () => {
    try {
      await deleteFiles(Array.from(selected));
      closeModal("delete");
      loadFiles(currentPath);
    } catch (err: unknown) {
      alert(`Delete failed: ${errMessage(err, "unknown error")}`);
    }
  };

  /** Move all selected items to a chosen destination and refresh. */
  const handleMove = async (destination: string) => {
    try {
      await moveFiles(Array.from(selected), destination);
      closeModal("move");
      loadFiles(currentPath);
    } catch (err: unknown) {
      alert(`Move failed: ${errMessage(err, "unknown error")}`);
    }
  };

  /** Rename the single selected item and refresh the view. */
  const handleRename = async (newName: string) => {
    const targetPath = Array.from(selected)[0];
    if (!targetPath) return;
    try {
      await renameFile(targetPath, newName);
      closeModal("rename");
      loadFiles(currentPath);
    } catch (err: unknown) {
      alert(`Rename failed: ${errMessage(err, "unknown error")}`);
    }
  };

  /** Create a new folder inside the current directory and optionally move selected files into it. */
  const handleCreateFolder = async (name: string) => {
    try {
      const selectedPaths = Array.from(selected);
      const isGrouping = selectedPaths.length > 0;
      
      const res = await createFolder(currentPath, name);
      
      if (isGrouping) {
        await moveFiles(selectedPaths, res.path);
      }
      
      closeModal("createFolder");
      loadFiles(currentPath);
    } catch (err: unknown) {
      alert(`Operation failed: ${errMessage(err, "unknown error")}`);
    }
  };

  // ── AI Operations ──────────────────────────────────────────────

  /** Toggle the AI assistant panel. */
  const handleAITools = () =>
    setModals((prev) => ({ ...prev, aiTab: !prev.aiTab }));

  const handleOpenOrganizeWizard = () => {
    const hasDraft = Object.keys(organizeDraftRef.current).length > 0;
    setOrganizePhase((prev) => {
      if (prev === "analyzing" || prev === "executing") return prev;
      return hasDraft ? "review" : "intro";
    });
    setOrganizeModalOpen(true);
  };

  const handleOrganizeMinimize = () => {
    setOrganizeModalOpen(false);
  };

  const handleDiscardOrganizePlan = () => {
    if (organizeJobIdRef.current) {
      cancelOrganize(organizeJobIdRef.current).catch(() => { });
    }
    organizeAbortRef.current?.abort();
    organizeAbortRef.current = null;
    organizeJobIdRef.current = null;
    stopProgressPolling();
    setOrganizeDraft({});
    setOrganizeUnmatched([]);
    setOrganizeConfidence({});
    setOrganizeProgress(null);
    setOrganizePhase("intro");
    setOrganizeModalOpen(false);
  };

  const handleCancelOrganizeAnalysis = () => {
    if (organizeJobIdRef.current) {
      cancelOrganize(organizeJobIdRef.current).catch(console.error);
    }
    organizeAbortRef.current?.abort();
    stopProgressPolling();
  };

  const handleRenameOrganizeCategory = (oldName: string, newName: string) => {
    const trimmed = newName.trim().replace(/[\\/:*?"<>|]+/g, "");
    if (!trimmed || trimmed === oldName) return;
    setOrganizeDraft((prev) => {
      if (!(oldName in prev)) return prev;
      let target = trimmed;
      let n = 2;
      while (target !== oldName && target in prev) {
        target = `${trimmed} (${n++})`;
      }
      const next: Record<string, string[]> = {};
      for (const [k, files] of Object.entries(prev)) {
        next[k === oldName ? target : k] = files;
      }
      return next;
    });
    setOrganizeConfidence((prev) => {
      if (!(oldName in prev)) return prev;
      const next: Record<string, number> = {};
      for (const [k, v] of Object.entries(prev)) {
        next[k === oldName ? trimmed : k] = v;
      }
      return next;
    });
    logAI(`✏️ "${oldName}" → "${trimmed}"`);
  };

  const runAnalysis = async (isScanOnly: boolean = false) => {
    if (!currentPath) {
      alert("Navigate to a folder first.");
      return;
    }
    const ac = new AbortController();
    organizeAbortRef.current = ac;
    setOrganizePhase("analyzing");
    setOrganizeProgress({ stage: "starting", percent: 0, message: "Preparing...", ts: Date.now() / 1000 });

    const jobId = makeJobId();
    organizeJobIdRef.current = jobId;
    stopProgressPolling();
    organizeProgressTimerRef.current = window.setInterval(async () => {
      try {
        const snap = await getOrganizeProgress(jobId);
        setOrganizeProgress(snap);
      } catch {
        /* swallow */
      }
    }, 600);

    try {
      const preferredNames = organizePreferredNamesInput
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);

      await analyzeFolder(currentPath, "local", preferredNames, ac.signal, jobId, isScanOnly, organizeMinSize);
      if (!organizeAbortRef.current || organizeAbortRef.current !== ac) return;

      let res = null;
      while (true) {
        if (ac.signal.aborted) throw new Error("AbortError");
        try {
          res = await getOrganizeResult(jobId);
          break;
        } catch (err: any) {
          if (err.status === 404) {
            await new Promise((resolve) => setTimeout(resolve, 1000));
            continue;
          }
          throw err;
        }
      }

      if (!organizeAbortRef.current || organizeAbortRef.current !== ac) return;

      if (isScanOnly) {
        setOrganizePhase("completed");
        loadFiles(currentPath);
        return;
      }

      const names = Object.keys(res.categories || {});
      const unmatched = res.unmatched ?? [];
      if (names.length === 0 && unmatched.length === 0) {
        setOrganizePhase("intro");
        alert("No files to group in this folder.");
        return;
      }

      setOrganizeDraft(res.categories);
      setOrganizeUnmatched(unmatched);
      setOrganizeConfidence(res.confidence ?? {});
      setOrganizeMode(res.mode ?? "clustering");
      setOrganizePhase("review");
    } catch (err: unknown) {
      const aborted =
        (err instanceof DOMException && err.name === "AbortError") ||
        (err instanceof Error && (err.name === "AbortError" || err.message === "AbortError"));
      if (aborted) {
        setOrganizePhase("intro");
        return;
      }
      const message = err instanceof Error ? err.message : String(err);
      alert(`Analysis failed: ${message}`);
      setOrganizePhase("intro");
    } finally {
      stopProgressPolling();
      setOrganizeProgress(null);
      if (organizeAbortRef.current === ac) organizeAbortRef.current = null;
    }
  };

  const handleStartOrganizeAnalysis = () => runAnalysis(false);
  const handleStartScan = () => runAnalysis(true);

  const handleConfirmOrganizeMoves = async () => {
    const plan = organizeDraftRef.current;
    if (!currentPath || Object.keys(plan).length === 0) return;
    setOrganizePhase("executing");

    try {
      await executeFolderOrganize(currentPath, plan);
      setOrganizeDraft({});
      setOrganizeUnmatched([]);
      setOrganizeConfidence({});
      setOrganizePhase("completed");
      loadFiles(currentPath);
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : String(err);
      alert(`Move failed: ${message}`);
      setOrganizePhase("review");
    }
  };

  const handleClearDatabase = async () => {
    if (!window.confirm("Are you sure you want to clear all AI memory (embeddings/metadata)?")) return;
    try {
      await clearDatabase();
      setOrganizeDraft({});
      setOrganizeUnmatched([]);
      setOrganizeConfidence({});
      setOrganizePhase("intro");
      alert("AI database cleared successfully.");
    } catch (err: unknown) {
      alert(`Error: ${errMessage(err, "Clear failed")}`);
    }
  };

  // ── Render ─────────────────────────────────────────────────────

  return (
    <div className="app-container">
      <Sidebar onNavigate={setCurrentPath} currentPath={currentPath} />

      <main className="main-content">
        {!organizeModalOpen &&
          (organizePhase === "analyzing" ||
            organizePhase === "executing" ||
            (organizePhase === "review" && Object.keys(organizeDraft).length > 0)) && (
            <button
              type="button"
              className="organize-floating-status"
              onClick={handleOpenOrganizeWizard}
              title="Open organization status"
            >
              <span className="organize-floating-dot" data-phase={organizePhase} aria-hidden />
              <span className="organize-floating-text">
                {organizePhase === "analyzing" && "Organizing · Analyzing files..."}
                {organizePhase === "executing" && "Organizing · Moving files..."}
                {organizePhase === "review" && "Organizing · Ready for review"}
              </span>
            </button>
          )}

        <header className="header">
          <Breadcrumb path={currentPath} onNavigate={setCurrentPath} />
          <Toolbar
            selectedCount={selected.size}
            onDelete={() => openModal("delete")}
            onMove={() => openModal("move")}
            onRename={() => openModal("rename")}
            onCreateFolder={() => openModal("createFolder")}
            onRefresh={() => loadFiles(currentPath)}
            onOrganizeFolder={handleOpenOrganizeWizard}
            isDrivesView={!currentPath}
            onAITools={handleAITools}
            onClearDatabase={handleClearDatabase}
            onAIRename={() => openModal("aiRename")}
            onSelectAll={handleSelectAll}
            allSelected={
              (smartFilteredItems || items).length > 0 &&
              (smartFilteredItems || items).every((i) => selected.has(i.path))
            }
            onSmartFilter={setFilterQuery}
            filterQuery={filterQuery}
            isSmartFiltering={isSmartFiltering}
            activeFilters={activeFilters}
            onRemoveFilter={removeActiveFilter}
          />
        </header>

        <div className="content-workspace">
          <div className="content-area">
            {loading ? (
              <div className="loading-state">Loading...</div>
            ) : error ? (
              <div className="error-state">
                <p>Error: {error}</p>
                <button className="btn btn-secondary" onClick={() => loadFiles(currentPath)}>
                  Retry
                </button>
              </div>
            ) : (
              <FileList
                items={smartFilteredItems || items}
                selected={selected}
                onSelect={handleSelect}
                onOpen={handleOpen}
              />
            )}
          </div>

          {modals.aiTab && (
            <AITab
              onClose={() => closeModal("aiTab")}
              currentPath={currentPath}
            />
          )}
        </div>
      </main>

      <OrganizeModal
        isOpen={organizeModalOpen}
        onMinimize={handleOrganizeMinimize}
        phase={organizePhase}
        folderPath={currentPath}
        draft={organizeDraft}
        onDraftChange={setOrganizeDraft}
        unmatched={organizeUnmatched}
        onUnmatchedChange={setOrganizeUnmatched}
        progress={organizeProgress}
        preferredNamesInput={organizePreferredNamesInput}
        setPreferredNamesInput={setOrganizePreferredNamesInput}
        minFolderSize={organizeMinSize}
        setMinFolderSize={setOrganizeMinSize}
        mode={organizeMode}
        loadingExecution={organizePhase === "executing"}
        onStartAnalysis={handleStartOrganizeAnalysis}
        onStartScan={handleStartScan}
        onCancelAnalysis={handleCancelOrganizeAnalysis}
        onConfirmMoves={handleConfirmOrganizeMoves}
        onDiscardPlan={handleDiscardOrganizePlan}
        onRenameCategory={handleRenameOrganizeCategory}
      />

      {modals.delete && (
        <DeleteModal
          paths={Array.from(selected)}
          onConfirm={handleDelete}
          onCancel={() => closeModal("delete")}
        />
      )}

      {modals.move && (
        <MoveModal
          sources={Array.from(selected)}
          onConfirm={handleMove}
          onCancel={() => closeModal("move")}
        />
      )}

      {modals.rename && (
        <RenameModal
          currentName={items.find((i) => i.path === Array.from(selected)[0])?.name || ""}
          onConfirm={handleRename}
          onCancel={() => closeModal("rename")}
        />
      )}

      {modals.createFolder && (
        <CreateFolderModal
          onConfirm={handleCreateFolder}
          onCancel={() => closeModal("createFolder")}
          selectedCount={selected.size}
        />
      )}
      {modals.aiRename && (
        <AIRenameModal
          path={currentPath}
          paths={selected.size > 0 ? Array.from(selected) : undefined}
          onClose={() => closeModal("aiRename")}
          onSuccess={() => loadFiles(currentPath)}
        />
      )}
    </div>
  );
}

export default App;
