import { useState, useEffect } from "react";
import { getUserHome } from "../services/api";

interface SidebarProps {
  onNavigate: (path: string) => void;
  currentPath: string;
}

export default function Sidebar({ onNavigate, currentPath }: SidebarProps) {
  const [userHome, setUserHome] = useState("");

  useEffect(() => {
    getUserHome()
      .then((res) => setUserHome(res.home))
      .catch(() => {});
  }, []);

  const quickAccess = [
    { label: "Desktop", path: userHome ? `${userHome}/Desktop` : "" },
    { label: "Documents", path: userHome ? `${userHome}/Documents` : "" },
    { label: "Downloads", path: userHome ? `${userHome}/Downloads` : "" },
  ];

  return (
    <aside className="sidebar">
      <div className="sidebar-header">
        <svg
          className="sidebar-logo"
          width="20"
          height="20"
          viewBox="0 0 24 24"
          fill="none"
          xmlns="http://www.w3.org/2000/svg"
        >
          {/* Front Folder Cover - Centered */}
          <path
            className="folder-front"
            d="M3 18V7C3 5.89543 3.89543 5 5 5H9.5C10.0304 5 10.5391 5.21071 10.9142 5.58579L12.4142 7.08579C12.7893 7.46086 13.298 7.67157 13.8284 7.67157H19C20.1046 7.67157 21 8.57614 21 9.67157V18C21 19.1046 20.1046 20 19 20H5C3.89543 20 3 19.1046 3 18Z"
            fill="var(--bg-surface)"
            stroke="var(--primary)"
            strokeWidth="1.8"
            strokeLinejoin="round"
          />
          <line
            className="folder-front-line"
            x1="6"
            y1="12"
            x2="15"
            y2="12"
            stroke="var(--primary)"
            strokeWidth="1.5"
            strokeLinecap="round"
            opacity="0.35"
          />
          <line
            className="folder-front-line"
            x1="6"
            y1="15"
            x2="11"
            y2="15"
            stroke="var(--primary)"
            strokeWidth="1.5"
            strokeLinecap="round"
            opacity="0.35"
          />
        </svg>
        <span>File Manager</span>
      </div>

      <nav className="sidebar-nav">
        <div className="sidebar-section-title">Quick Access</div>
        <button
          className={`sidebar-item ${currentPath === "" ? "active" : ""}`}
          onClick={() => onNavigate("")}
        >
          <span>Drives</span>
        </button>
        {quickAccess.map((item) => (
          <button
            key={item.label}
            className={`sidebar-item ${item.path && currentPath === item.path ? "active" : ""}`}
            onClick={() => item.path && onNavigate(item.path)}
            disabled={!item.path}
          >
            <span>{item.label}</span>
          </button>
        ))}
      </nav>
    </aside>
  );
}
