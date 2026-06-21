import { useState, useEffect } from 'react';
import { X, Loader2, AlertCircle } from 'lucide-react';
import { proposeRename, executeRename } from '../services/api';

interface Proposal {
  path: string;
  old_name: string;
  new_name: string;
  selected?: boolean;
}

interface AIRenameModalProps {
  path: string;
  paths?: string[]; // Optional specific files to rename
  onClose: () => void;
  onSuccess: () => void;
}

export default function AIRenameModal({ path, paths, onClose, onSuccess }: AIRenameModalProps) {
  const [started, setStarted] = useState(false);
  const [loading, setLoading] = useState(false);
  const [proposals, setProposals] = useState<Proposal[]>([]);
  const [executing, setExecuting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (started) {
      fetchProposals();
    }
  }, [started, path, paths]);

  const fetchProposals = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await proposeRename(path, paths);
      setProposals(data.proposals.map((p: any) => ({ ...p, selected: true })));
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleExecute = async () => {
    const selected = proposals.filter(p => p.selected);
    if (selected.length === 0) return;

    setExecuting(true);
    try {
      await executeRename(selected);
      onSuccess();
      onClose();
    } catch (err: any) {
      setError(err.message);
      setExecuting(false);
    }
  };

  const toggleSelect = (index: number) => {
    const next = [...proposals];
    next[index].selected = !next[index].selected;
    setProposals(next);
  };

  return (
    <div className="modal-overlay">
      <div className="modal modal-rename">
        <div className="modal-header">
          <div className="modal-title-group">
            <h3>AI Smart Rename</h3>
          </div>
          <button className="modal-close" onClick={onClose}>
            <X size={18} />
          </button>
        </div>

        <div className="modal-body">
          {!started ? (
            <div className="intro-state">
              <p>AI will analyze your files and suggest descriptive names based on their content.</p>
              <p className="input-hint mt-2">This process uses the local AI engine and may take a few seconds.</p>
              <button
                className="btn btn-primary"
                onClick={() => setStarted(true)}
              >
                Start AI Analysis
              </button>
            </div>
          ) : loading ? (
            <div className="loading-state">
              <Loader2 className="animate-spin" size={32} />
              <p>Analyzing files and generating descriptive names...</p>
            </div>
          ) : error ? (
            <div className="error-state">
              <AlertCircle size={32} className="text-dim" />
              <p>{error}</p>
              <button className="btn btn-primary" onClick={fetchProposals}>Retry</button>
            </div>
          ) : proposals.length === 0 ? (
            <div className="empty-state">
              <p>No indexed files found in this folder to rename.</p>
              <p className="input-hint">Files must be indexed by AI first to generate smart names.</p>
            </div>
          ) : (
            <div className="rename-table-container">
              <table className="rename-table">
                <thead>
                  <tr>
                    <th style={{ width: '48px', textAlign: 'center' }}></th>
                    <th>Current Name</th>
                    <th>AI Proposed Name</th>
                  </tr>
                </thead>
                <tbody>
                  {proposals.map((p, i) => (
                    <tr key={i} className={p.selected ? 'selected' : ''} onClick={() => toggleSelect(i)}>
                      <td style={{ textAlign: 'center' }}>
                        <div className={`checkbox-mock ${p.selected ? 'checked' : ''}`} />
                      </td>
                      <td className="old-name">{p.old_name}</td>
                      <td className="new-name">{p.new_name}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="modal-footer" style={{ display: 'flex', gap: '8px' }}>
          {started && proposals.length > 0 && (
            <button
              className="btn btn-primary"
              onClick={handleExecute}
              disabled={loading || executing || proposals.filter(p => p.selected).length === 0}
            >
              {executing ? <><Loader2 size={16} className="animate-spin" /> Applying...</> : 'Apply Renames'}
            </button>
          )}
          <div style={{ flex: 1 }} />
          <button className="btn btn-secondary" onClick={onClose} disabled={executing}>Cancel</button>
        </div>
      </div>
    </div>
  );
}
