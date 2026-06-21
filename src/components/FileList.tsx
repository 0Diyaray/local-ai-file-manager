import { Folder, FileText, FileImage } from "lucide-react";
import type { FileItem } from "../types";

interface FileListProps {
  items: FileItem[];
  selected: Set<string>;
  onSelect: (path: string, multi: boolean) => void;
  onOpen: (item: FileItem) => void;
}

function formatSize(bytes: number): string {
  if (bytes === 0) return "—";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const i = Math.floor(Math.log(bytes) / Math.log(1024));
  return `${(bytes / Math.pow(1024, i)).toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
}

function formatDate(timestamp: number): string {
  if (timestamp === 0) return "—";
  return new Date(timestamp * 1000).toLocaleDateString("en-US", {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function getFileIcon(item: FileItem) {
  if (item.is_directory) return <Folder size={18} strokeWidth={1.5} className="icon-folder" />;

  const ext = item.name.split(".").pop()?.toLowerCase() || "";

  // Visual distinction for images, but with minimal noise
  if (["jpg", "jpeg", "png", "gif", "bmp", "svg", "webp"].includes(ext))
    return <FileImage size={18} strokeWidth={1.5} className="icon-main" />;

  // All other documents/files use a standard file icon
  return <FileText size={18} strokeWidth={1.5} className="icon-main" />;
}

export default function FileList({ items, selected, onSelect, onOpen }: FileListProps) {
  if (items.length === 0) {
    return (
      <div className="file-list-empty">
        <Folder size={48} strokeWidth={1} />
        <p>This folder is empty</p>
      </div>
    );
  }

  return (
    <div className="file-list">
      <table>
        <thead>
          <tr>
            <th className="col-check"></th>
            <th className="col-name">Name</th>
            <th className="col-size">Size</th>
            <th className="col-date">Last Modified</th>
          </tr>
        </thead>
        <tbody>
          {items.map((item) => (
            <tr
              key={item.path}
              className={selected.has(item.path) ? "selected" : ""}
              onClick={(e) => onSelect(item.path, e.ctrlKey || e.metaKey)}
              onDoubleClick={() => onOpen(item)}
            >
              <td className="col-check" onClick={(e) => e.stopPropagation()}>
                <input
                  type="checkbox"
                  checked={selected.has(item.path)}
                  onChange={() => {
                    onSelect(item.path, true);
                  }}
                />
              </td>
              <td className="col-name">
                <span className="file-name">
                  {getFileIcon(item)}
                  <div className="file-name-container">
                    <div className="file-name-row">
                      <span className="file-name-text">{item.name}</span>
                      {item.score !== undefined && item.score > 0 && (
                        <span className="score-badge" title={`Semantic Match Score: ${Math.round(item.score * 100)}%`}>
                          {Math.round(item.score * 100)}%
                        </span>
                      )}
                    </div>
                  </div>
                </span>
              </td>
              <td className="col-size">{item.is_directory ? "—" : formatSize(item.size)}</td>
              <td className="col-date">{formatDate(item.modified)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
