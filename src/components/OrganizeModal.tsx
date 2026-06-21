import { useRef, useState, useMemo } from "react";
import {
  X,
  Loader2,
  Check,
  Pencil,
  FileText,
  Folder,
  FolderMinus,
} from "lucide-react";
import type { OrganizeProgress, OrganizeMode } from "../types";

export type OrganizeWizardPhase = "intro" | "analyzing" | "review" | "executing" | "completed";

const UNMATCHED_KEY = "__unmatched__";

interface OrganizeModalProps {
  isOpen: boolean;
  onMinimize: () => void;
  phase: OrganizeWizardPhase;
  folderPath: string;
  draft: Record<string, string[]>;
  onDraftChange: (next: Record<string, string[]>) => void;
  unmatched: string[];
  onUnmatchedChange: (next: string[]) => void;
  progress: OrganizeProgress | null;
  preferredNamesInput: string;
  setPreferredNamesInput: (value: string) => void;
  minFolderSize: number;
  setMinFolderSize: (value: number) => void;
  mode: OrganizeMode;
  loadingExecution: boolean;
  onStartAnalysis: () => void;
  onStartScan: () => void;
  onCancelAnalysis: () => void;
  onConfirmMoves: () => void;
  onDiscardPlan: () => void;
  onRenameCategory: (oldName: string, newName: string) => void;
}

type DragPayload = { fromCategory: string; filename: string };

function parseDragPayload(data: string): DragPayload | null {
  try {
    const p = JSON.parse(data) as DragPayload;
    if (typeof p?.fromCategory === "string" && typeof p?.filename === "string") return p;
  } catch {
    /* ignore */
  }
  return null;
}

export default function OrganizeModal({
  isOpen,
  onMinimize,
  phase,
  folderPath,
  draft,
  onDraftChange,
  unmatched,
  onUnmatchedChange,
  progress,
  preferredNamesInput,
  setPreferredNamesInput,
  minFolderSize,
  setMinFolderSize,
  mode,
  loadingExecution,
  onStartAnalysis,
  onStartScan,
  onCancelAnalysis,
  onConfirmMoves,
  onDiscardPlan,
  onRenameCategory,
}: OrganizeModalProps) {
  const [dragOverCategory, setDragOverCategory] = useState<string | null>(null);
  const [editingCategory, setEditingCategory] = useState<string | null>(null);
  const [editingValue, setEditingValue] = useState<string>("");



  const draggedRef = useRef<DragPayload | null>(null);

  const totalFiles = useMemo(() => {
    let n = unmatched.length;
    for (const files of Object.values(draft)) n += files.length;
    return n;
  }, [draft, unmatched]);

  if (!isOpen) return null;

  const categoryNames = Object.keys(draft);
  const basename = (p: string) => p.replace(/^.*[/\\]/, "");

  const moveFileToCategory = (fromCategory: string, filename: string, toCategory: string) => {
    if (fromCategory === toCategory) return;

    if (fromCategory === UNMATCHED_KEY) {
      onUnmatchedChange(unmatched.filter((f) => f !== filename));
    } else if (draft[fromCategory]) {
      const nextDraft: Record<string, string[]> = {};
      for (const [k, files] of Object.entries(draft)) {
        nextDraft[k] = k === fromCategory ? files.filter((f) => f !== filename) : [...files];
      }
      if (toCategory !== UNMATCHED_KEY && nextDraft[toCategory]) {
        if (!nextDraft[toCategory].includes(filename)) nextDraft[toCategory].push(filename);
      }
      onDraftChange(nextDraft);
      if (toCategory === UNMATCHED_KEY) {
        if (!unmatched.includes(filename)) onUnmatchedChange([...unmatched, filename]);
      }
      return;
    }

    if (toCategory === UNMATCHED_KEY) {
      if (!unmatched.includes(filename)) onUnmatchedChange([...unmatched, filename]);
    } else if (draft[toCategory]) {
      const nextDraft: Record<string, string[]> = {};
      for (const [k, files] of Object.entries(draft)) {
        nextDraft[k] = [...files];
      }
      if (!nextDraft[toCategory].includes(filename)) nextDraft[toCategory].push(filename);
      onDraftChange(nextDraft);
    }
  };

  const handleDropOnCategory = (toCategory: string, e: React.DragEvent) => {
    e.preventDefault();
    setDragOverCategory(null);
    const raw = e.dataTransfer.getData("application/json") || e.dataTransfer.getData("text/plain") || "";
    let payload = parseDragPayload(raw);
    if (!payload && draggedRef.current) payload = draggedRef.current;
    draggedRef.current = null;
    if (!payload) return;
    moveFileToCategory(payload.fromCategory, payload.filename, toCategory);
  };

  const beginEdit = (cat: string) => {
    setEditingCategory(cat);
    setEditingValue(cat);
  };
  const commitEdit = () => {
    if (editingCategory && editingValue.trim() && editingValue !== editingCategory) {
      onRenameCategory(editingCategory, editingValue);
    }
    setEditingCategory(null);
    setEditingValue("");
  };
  const cancelEdit = () => {
    setEditingCategory(null);
    setEditingValue("");
  };

  const renderFileChip = (cat: string, fname: string) => (
    <li
      key={`${cat}-${fname}`}
      className="organize-file-chip"
      draggable
      onDragStart={(e) => {
        const payload: DragPayload = { fromCategory: cat, filename: fname };
        draggedRef.current = payload;
        const serialized = JSON.stringify(payload);
        e.dataTransfer.setData("application/json", serialized);
        e.dataTransfer.setData("text/plain", serialized);
        e.dataTransfer.effectAllowed = "move";
      }}
      onDragEnd={() => {
        draggedRef.current = null;
        setDragOverCategory(null);
      }}
    >
      <FileText size={14} className="text-dim" />
      <span className="organize-file-name" title={fname} style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
        {basename(fname)}
      </span>
    </li>
  );

  const reviewProgressPercent = progress?.percent ?? 0;
  const reviewProgressMessage = progress?.message ?? "";

  return (
    <div
      className="modal-overlay organize-modal-overlay"
      onClick={(e) => {
        if (e.target === e.currentTarget) onMinimize();
      }}
    >
      <div className="modal modal-organize" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div className="modal-title-group">
            <h3>Organize Folder</h3>
          </div>
          <button
            type="button"
            className="modal-close"
            onClick={phase === "completed" ? onDiscardPlan : onMinimize}
          >
            <X size={18} />
          </button>
        </div>

        <div className="modal-body organize-modal-body">
          <div className="organize-path-header">
            <span>{folderPath || "No path selected"}</span>
          </div>

          {phase === "intro" && (
            <div className="organize-step intro-step">
              <div className="organize-content-centered">
                <p className="organize-description">
                  AI will analyze your files and suggest a logical folder structure based on their content.
                  You can review and refine the results before any files are moved.
                </p>

                <div className="organize-form-group">
                  <label className="input-label">Target Folders (Optional)</label>
                  <input
                    type="text"
                    className="input"
                    placeholder="e.g. Invoices, Reports, Photos"
                    value={preferredNamesInput}
                    onChange={(e) => setPreferredNamesInput(e.target.value)}
                  />
                  <p className="input-hint">
                    Separate names with commas. If left empty, AI will discover categories automatically.
                  </p>
                </div>

                <div className="organize-form-group">
                  <label className="input-label">Minimum Files Per Folder</label>
                  <div className="flex items-center gap-4">
                    <input
                      type="range"
                      min="1"
                      max="10"
                      step="1"
                      className="input-range flex-1"
                      value={minFolderSize}
                      onChange={(e) => setMinFolderSize(parseInt(e.target.value, 10))}
                    />
                    <span className="min-size-badge">{minFolderSize}</span>
                  </div>
                  <p className="input-hint">
                    AI will try to avoid creating folders with fewer than {minFolderSize} files.
                  </p>
                </div>

                <div className="organize-review-actions">
                  <button type="button" className="btn btn-secondary" onClick={onStartScan}>
                    Just Index
                  </button>
                  <button type="button" className="btn btn-primary" onClick={onStartAnalysis}>
                    Start Organizing
                  </button>
                  <div style={{ flex: 1 }} />
                  <button type="button" className="btn btn-secondary" onClick={onMinimize}>
                    Cancel
                  </button>
                </div>
              </div>
            </div>
          )}

          {phase === "analyzing" && (
            <div className="organize-step organize-center">
              <Loader2 size={32} className="animate-spin text-dim" />
              <div className="organize-progress-container">
                <div className="organize-progress-track">
                  <div
                    className="organize-progress-fill"
                    style={{ width: `${reviewProgressPercent}%` }}
                  />
                </div>
                <div className="organize-progress-info">
                  <span className="progress-label">{progress?.stage || "Processing"}</span>
                  <span className="progress-percent">{Math.round(reviewProgressPercent)}%</span>
                </div>
                <p className="progress-message">{reviewProgressMessage || "Analyzing files..."}</p>
              </div>
              <button type="button" className="btn btn-secondary" onClick={onCancelAnalysis}>
                Cancel
              </button>
            </div>
          )}

          {phase === "review" && (categoryNames.length > 0 || unmatched.length > 0) && (
            <div className="organize-step review-step">
              <div className="review-stats">
                <div className="stat-item">
                  <span className="stat-value">{totalFiles}</span>
                  <span className="stat-label">Files</span>
                </div>
                <div className="stat-item">
                  <span className="stat-value">{categoryNames.length}</span>
                  <span className="stat-label">Folders</span>
                </div>
                <div className="stat-item">
                  <span className="stat-value" style={{ textTransform: 'capitalize' }}>
                    {mode.replace('_', ' ')}
                  </span>
                  <span className="stat-label">Method</span>
                </div>
              </div>


              <div className="organize-grid">
                {categoryNames.map((cat) => (
                  <div
                    key={cat}
                    className={`organize-folder-card ${dragOverCategory === cat ? "drag-active" : ""}`}
                    onDragOver={(e) => {
                      e.preventDefault();
                      e.dataTransfer.dropEffect = "move";
                      setDragOverCategory(cat);
                    }}
                    onDragLeave={() => setDragOverCategory((c) => (c === cat ? null : c))}
                    onDrop={(e) => handleDropOnCategory(cat, e)}
                  >
                    <div className="folder-card-header">
                      {editingCategory === cat ? (
                        <input
                          autoFocus
                          className="folder-rename-input"
                          value={editingValue}
                          onChange={(e) => setEditingValue(e.target.value)}
                          onBlur={commitEdit}
                          onKeyDown={(e) => {
                            if (e.key === "Enter") commitEdit();
                            else if (e.key === "Escape") cancelEdit();
                          }}
                        />
                      ) : (
                        <button
                          type="button"
                          className="folder-name-btn"
                          onClick={() => beginEdit(cat)}
                        >
                          <Folder size={16} className="text-primary" fill="currentColor" fillOpacity={0.2} />
                          <span style={{flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap'}}>{cat}</span>
                          <Pencil size={12} className="edit-icon" />
                        </button>
                      )}
                      <span className="file-count">{draft[cat].length}</span>
                    </div>
                    <ul className="folder-file-list">
                      {draft[cat].map((fname) => renderFileChip(cat, fname))}
                    </ul>
                  </div>
                ))}

                <div
                  className={`organize-folder-card unmatched-card ${dragOverCategory === UNMATCHED_KEY ? "drag-active" : ""}`}
                  onDragOver={(e) => {
                    e.preventDefault();
                    e.dataTransfer.dropEffect = "move";
                    setDragOverCategory(UNMATCHED_KEY);
                  }}
                  onDragLeave={() => setDragOverCategory((c) => (c === UNMATCHED_KEY ? null : c))}
                  onDrop={(e) => handleDropOnCategory(UNMATCHED_KEY, e)}
                >
                  <div className="folder-card-header">
                    <div className="folder-name-btn" style={{cursor: 'default', display: 'flex', alignItems: 'center', gap: '6px', flex: 1}}>
                      <FolderMinus size={16} className="text-dim" />
                      <span className="folder-name" style={{flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap'}}>Uncategorized</span>
                    </div>
                    <span className="file-count">{unmatched.length}</span>
                  </div>
                  <ul className="folder-file-list">
                    {unmatched.map((fname) => renderFileChip(UNMATCHED_KEY, fname))}
                  </ul>
                  {unmatched.length === 0 && (
                    <div className="empty-state">No files remaining</div>
                  )}
                </div>
              </div>

              <div className="organize-review-actions">
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={onDiscardPlan}
                  disabled={loadingExecution}
                >
                  Discard
                </button>
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={onConfirmMoves}
                  disabled={loadingExecution || categoryNames.length === 0}
                >
                  {loadingExecution ? (
                    <>
                      <Loader2 size={16} className="animate-spin" />
                      <span>Processing...</span>
                    </>
                  ) : (
                    <>
                      <Check size={16} />
                      <span>Confirm Organization</span>
                    </>
                  )}
                </button>
              </div>
            </div>
          )}

          {phase === "executing" && (
            <div className="organize-step organize-center">
              <Loader2 size={32} className="animate-spin text-primary" />
              <p className="executing-text">Moving files to their new folders...</p>
            </div>
          )}

          {phase === "completed" && (
            <div className="organize-step organize-center success-step">
              <div className="success-icon-wrapper">
                <Check size={32} className="text-success animate-in zoom-in duration-300" />
              </div>
              <h4 className="success-title">Ready</h4>
              <p className="success-text">
                Files have been processed.
              </p>
              <button type="button" className="btn btn-primary mt-4" onClick={onDiscardPlan}>
                Close
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
