import { useState } from "react";
import { X, FolderPlus } from "lucide-react";

interface CreateFolderModalProps {
  onConfirm: (name: string) => void;
  onCancel: () => void;
  selectedCount?: number;
}

export default function CreateFolderModal({ onConfirm, onCancel, selectedCount = 0 }: CreateFolderModalProps) {
  const [name, setName] = useState("");

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = name.trim();
    if (trimmed) {
      onConfirm(trimmed);
    }
  }

  const isGrouping = selectedCount > 0;

  return (
    <div className="modal-overlay" onClick={onCancel}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h3>
            <FolderPlus size={18} />
            {isGrouping ? "Group to Folder" : "New Folder"}
          </h3>
          <button className="modal-close" onClick={onCancel}>
            <X size={18} />
          </button>
        </div>
        <form onSubmit={handleSubmit}>
          <div className="modal-body">
            {isGrouping && (
              <div style={{ 
                fontSize: "0.85rem", 
                color: "var(--text-muted)", 
                marginBottom: "16px",
                background: "var(--bg-app)",
                padding: "10px 12px",
                borderRadius: "6px",
                border: "1px solid var(--border-subtle)"
              }}>
                This will create a new folder and move the <strong>{selectedCount}</strong> selected item{selectedCount > 1 ? "s" : ""} into it.
              </div>
            )}
            <label className="input-label">Folder name</label>
            <input
              type="text"
              className="input"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="New Folder"
              autoFocus
              spellCheck={false}
            />
          </div>
          <div className="modal-footer">
            <button type="button" className="btn btn-secondary" onClick={onCancel}>
              Cancel
            </button>
            <button type="submit" className="btn btn-primary" disabled={!name.trim()}>
              {isGrouping ? "Group Items" : "Create"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
