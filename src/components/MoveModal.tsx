import { useState, useEffect, useCallback } from "react";
import { Folder, ChevronRight, ChevronDown, X } from "lucide-react";
import { listFiles } from "../services/api";
import type { FileItem } from "../types";

interface MoveModalProps {
  sources: string[];
  onConfirm: (destination: string) => void;
  onCancel: () => void;
}

interface TreeNode {
  name: string;
  path: string;
  children: TreeNode[] | null;
  expanded: boolean;
  loading: boolean;
}

function TreeItem({
  node,
  selected,
  onSelect,
  onToggle,
}: {
  node: TreeNode;
  selected: string;
  onSelect: (path: string) => void;
  onToggle: (path: string) => void;
}) {
  return (
    <div className="tree-node">
      <div
        className={`tree-item ${selected === node.path ? "active" : ""}`}
        onClick={() => onSelect(node.path)}
      >
        <button
          className="tree-toggle"
          onClick={(e) => {
            e.stopPropagation();
            onToggle(node.path);
          }}
        >
          {node.expanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
        </button>
        <Folder size={16} className="icon-folder" />
        <span>{node.name}</span>
      </div>
      {node.expanded && node.children && (
        <div className="tree-children">
          {node.loading ? (
            <div className="tree-loading">Loading...</div>
          ) : node.children.length === 0 ? (
            <div className="tree-empty">Empty</div>
          ) : (
            node.children.map((child) => (
              <TreeItem
                key={child.path}
                node={child}
                selected={selected}
                onSelect={onSelect}
                onToggle={onToggle}
              />
            ))
          )}
        </div>
      )}
    </div>
  );
}

function createNode(item: FileItem): TreeNode {
  return {
    name: item.name,
    path: item.path,
    children: null,
    expanded: false,
    loading: false,
  };
}

// Immutable helper: update a node by path in the tree
function updateNodeInTree(nodes: TreeNode[], path: string, updater: (node: TreeNode) => TreeNode): TreeNode[] {
  return nodes.map((node) => {
    if (node.path === path) {
      return updater(node);
    }
    if (node.children) {
      return { ...node, children: updateNodeInTree(node.children, path, updater) };
    }
    return node;
  });
}

export default function MoveModal({ sources, onConfirm, onCancel }: MoveModalProps) {
  const [roots, setRoots] = useState<TreeNode[]>([]);
  const [selected, setSelected] = useState("");

  useEffect(() => {
    listFiles("")
      .then((res) => {
        const rootNodes = res.items
          .filter((item) => item.is_directory)
          .map((item) => createNode(item));
        setRoots(rootNodes);
      })
      .catch(() => {});
  }, []);

  const toggleNode = useCallback(async (path: string) => {
    setRoots((prev) => {
      // Find the node to check its state
      const findNode = (nodes: TreeNode[]): TreeNode | null => {
        for (const n of nodes) {
          if (n.path === path) return n;
          if (n.children) {
            const found = findNode(n.children);
            if (found) return found;
          }
        }
        return null;
      };

      const node = findNode(prev);
      if (!node) return prev;

      if (node.expanded) {
        // Collapse
        return updateNodeInTree(prev, path, (n) => ({ ...n, expanded: false }));
      }

      if (node.children !== null) {
        // Already loaded, just expand
        return updateNodeInTree(prev, path, (n) => ({ ...n, expanded: true }));
      }

      // Need to load children — set loading state
      return updateNodeInTree(prev, path, (n) => ({
        ...n,
        expanded: true,
        loading: true,
        children: [],
      }));
    });

    // Check if we need to fetch (only if children were null)
    try {
      const res = await listFiles(path);
      const childNodes = res.items
        .filter((item) => item.is_directory)
        .map((item) => createNode(item));

      setRoots((prev) =>
        updateNodeInTree(prev, path, (n) => ({
          ...n,
          loading: false,
          children: childNodes,
        }))
      );
    } catch {
      setRoots((prev) =>
        updateNodeInTree(prev, path, (n) => ({
          ...n,
          loading: false,
          children: [],
        }))
      );
    }
  }, []);

  return (
    <div className="modal-overlay" onClick={onCancel}>
      <div className="modal modal-move" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h3>Move {sources.length} {sources.length === 1 ? "item" : "items"}</h3>
          <button className="modal-close" onClick={onCancel}>
            <X size={18} />
          </button>
        </div>
        <div className="modal-body">
          <p>Select destination folder:</p>
          <div className="tree-container">
            {roots.map((node) => (
              <TreeItem
                key={node.path}
                node={node}
                selected={selected}
                onSelect={setSelected}
                onToggle={toggleNode}
              />
            ))}
          </div>
          {selected && (
            <div className="move-destination">
              Destination: <strong>{selected}</strong>
            </div>
          )}
        </div>
        <div className="modal-footer">
          <button className="btn btn-secondary" onClick={onCancel}>
            Cancel
          </button>
          <button
            className="btn btn-primary"
            onClick={() => onConfirm(selected)}
            disabled={!selected}
          >
            Move Here
          </button>
        </div>
      </div>
    </div>
  );
}
