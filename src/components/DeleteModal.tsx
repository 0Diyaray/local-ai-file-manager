import { AlertTriangle, X } from "lucide-react";

interface DeleteModalProps {
  paths: string[];
  onConfirm: () => void;
  onCancel: () => void;
}

export default function DeleteModal({ paths, onConfirm, onCancel }: DeleteModalProps) {
  return (
    <div className="modal-overlay" onClick={onCancel}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h3>
            <AlertTriangle size={18} className="icon-warning" />
            Confirm Delete
          </h3>
          <button className="modal-close" onClick={onCancel}>
            <X size={18} />
          </button>
        </div>
        <div className="modal-body">
          <p>Are you sure you want to delete the following {paths.length === 1 ? "item" : `${paths.length} items`}?</p>
          <ul className="delete-list">
            {paths.map((p) => (
              <li key={p}>{p.split("/").pop()}</li>
            ))}
          </ul>
          <p className="delete-warning">This action cannot be undone.</p>
        </div>
        <div className="modal-footer">
          <button className="btn btn-secondary" onClick={onCancel}>
            Cancel
          </button>
          <button className="btn btn-danger" onClick={onConfirm}>
            Delete
          </button>
        </div>
      </div>
    </div>
  );
}
