import { RefreshCw } from "lucide-react";

interface ToolbarProps {
  selectedCount: number;
  onDelete: () => void;
  onMove: () => void;
  onRename: () => void;
  onCreateFolder: () => void;
  onRefresh: () => void;
  onOrganizeFolder?: () => void;
  isDrivesView?: boolean;
  onAITools?: () => void;
  onClearDatabase?: () => void;
  onAIRename?: () => void;
  onSelectAll?: () => void;
  allSelected?: boolean;
  onSmartFilter?: (query: string) => void;
  filterQuery?: string;
  isSmartFiltering?: boolean;
  activeFilters?: any;
  onRemoveFilter?: (key: string) => void;
}

function getFilterLabel(key: string, val: any): string {
  switch (key) {
    case 'name_starts':
      return `Starts with: "${val}"`;
    case 'name_contains':
      return `Contains: "${val}"`;
    case 'extension':
      if (Array.isArray(val)) {
        return `Extension: ${val.map(v => String(v).toUpperCase()).join(', ')}`;
      }
      return `Extension: ${String(val).toUpperCase()}`;
    case 'file_type_group':
      const sVal = String(val);
      return `Type: ${sVal.charAt(0).toUpperCase() + sVal.slice(1)}`;
    case 'min_size_mb':
      return `Size > ${val} MB`;
    case 'max_size_mb':
      return `Size < ${val} MB`;
    case 'semantic_query':
      return `Concept: "${val}"`;
    default:
      return `${key}: ${val}`;
  }
}

export default function Toolbar({
  selectedCount,
  onDelete,
  onMove,
  onRename,
  onCreateFolder,
  onRefresh,
  onOrganizeFolder,
  isDrivesView,
  onAITools,
  onClearDatabase,
  onAIRename,
  onSelectAll,
  allSelected,
  onSmartFilter,
  filterQuery,
  isSmartFiltering,
  activeFilters,
  onRemoveFilter,
}: ToolbarProps) {
  const activeEntries = activeFilters
    ? Object.entries(activeFilters).filter(([key, val]) => key !== 'parsed_by' && val !== null && val !== undefined && val !== "")
    : [];


  return (
    <div className="toolbar">
      {/* Left: Standard File Actions */}
      <div className="toolbar-left">
        <button
          className="toolbar-btn btn-minimal"
          onClick={onSelectAll}
          title={allSelected ? 'Deselect All' : 'Select All'}
          disabled={isDrivesView}
        >
          <div className={`checkbox-mock ${allSelected ? 'checked' : ''}`} style={{ margin: 0 }} />
        </button>
        <div className="toolbar-divider" />
        <button
          className="toolbar-btn"
          onClick={onCreateFolder}
          disabled={isDrivesView}
        >
          <span>{selectedCount > 0 ? "Group to Folder" : "New Folder"}</span>
        </button>
        <div className="toolbar-divider" />
        <button
          className="toolbar-btn"
          onClick={onRename}
          disabled={isDrivesView || selectedCount !== 1}
        >
          <span>Rename</span>
        </button>
        <button
          className="toolbar-btn"
          onClick={onMove}
          disabled={isDrivesView || selectedCount === 0}
        >
          <span>Move</span>
        </button>
        <button
          className="toolbar-btn danger"
          onClick={onDelete}
          disabled={isDrivesView || selectedCount === 0}
        >
          <span>Delete</span>
        </button>
      </div>

      {/* Center: Smart Search */}
      <div className="toolbar-center">
        <div className="smart-filter-input-container">
          <input
            type="text"
            className="smart-filter-input"
            placeholder="Smart Filter..."
            value={filterQuery || ""}
            onChange={(e) => onSmartFilter?.(e.target.value)}
          />
          {isSmartFiltering && <div className="smart-filter-spinner" />}
          {filterQuery && !isSmartFiltering && (
            <button
              type="button"
              className="smart-filter-clear"
              onClick={() => onSmartFilter?.("")}
              title="Clear Filter"
            >
              ×
            </button>
          )}
        </div>

        {activeEntries.length > 0 && (
          <div className="smart-filter-tags">
            {activeEntries.map(([key, val]) => (
              <span key={key} className="smart-filter-tag">
                {getFilterLabel(key, val)}
                <button
                  type="button"
                  className="smart-filter-tag-close"
                  onClick={() => onRemoveFilter?.(key)}
                  title="Remove filter"
                >
                  ×
                </button>
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Right: AI Tools & Status */}
      <div className="toolbar-right">
        {selectedCount > 0 && (
          <span className="selection-count">{selectedCount} selected</span>
        )}
        <button
          type="button"
          className="toolbar-btn btn-minimal"
          onClick={onRefresh}
          title="Refresh"
        >
          <RefreshCw size={14} strokeWidth={1.5} />
        </button>
        <div className="toolbar-divider" />
        <button
          type="button"
          className="toolbar-btn btn-ai-primary"
          onClick={onOrganizeFolder}
          disabled={isDrivesView}
        >
          <span>Organize</span>
        </button>
        <button
          type="button"
          className="toolbar-btn"
          onClick={onAIRename}
          disabled={isDrivesView}
        >
          <span>Smart Rename</span>
        </button>
        <button
          type="button"
          className="toolbar-btn btn-minimal"
          onClick={onClearDatabase}
        >
          <span>Clear AI Memory</span>
        </button>
        <div className="toolbar-divider" />
        <button type="button" className="toolbar-btn" onClick={onAITools}>
          <span>AI Assistant</span>
        </button>
      </div>
    </div>
  );
}
