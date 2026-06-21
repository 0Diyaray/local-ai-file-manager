import { ChevronRight, ArrowUp } from "lucide-react";

interface BreadcrumbProps {
  path: string;
  onNavigate: (path: string) => void;
}

export default function Breadcrumb({ path, onNavigate }: BreadcrumbProps) {
  if (!path) {
    return (
      <div className="breadcrumb">
        <span className="breadcrumb-item active">My Computer</span>
      </div>
    );
  }

  const parts = path.split("/").filter(Boolean);
  const parentPath = parts.slice(0, -1).join("/");

  return (
    <div className="breadcrumb">
      <button 
        className="breadcrumb-item" 
        onClick={() => onNavigate(parentPath)}
        title="Up one level"
        style={{ display: "flex", alignItems: "center", justifyContent: "center", padding: "4px" }}
      >
        <ArrowUp size={16} />
      </button>
      <div className="breadcrumb-separator" style={{ height: "16px", width: "1px", backgroundColor: "var(--border-color)", margin: "0 4px" }} />
      <button className="breadcrumb-item" onClick={() => onNavigate("")}>
        My Computer
      </button>
      {parts.map((part, index) => {
        const fullPath = parts.slice(0, index + 1).join("/");
        const isLast = index === parts.length - 1;
        return (
          <span key={fullPath} className="breadcrumb-segment">
            <ChevronRight size={14} className="breadcrumb-separator" />
            {isLast ? (
              <span className="breadcrumb-item active">{part}</span>
            ) : (
              <button className="breadcrumb-item" onClick={() => onNavigate(fullPath)}>
                {part}
              </button>
            )}
          </span>
        );
      })}
    </div>
  );
}
