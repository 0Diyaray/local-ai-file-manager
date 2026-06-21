import React, { useEffect, useRef, useState } from "react";
import { Send, FileText } from "lucide-react";
import type { AskDatabaseSource, Message } from "../types";
import { askDatabase, openFile } from "../services/api";

type Mode = "chat" | "database";

interface AITabProps {
  onClose: () => void;
  /** Path the file browser is currently showing — offered as a scope filter. */
  currentPath?: string;
}

export default function AITab({
  onClose,
  currentPath,
}: AITabProps) {
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const [hasText, setHasText] = useState(false);
  const [useScope, setUseScope] = useState(false);

  // Database (RAG) state — kept locally
  const [dbBusy, setDbBusy] = useState(false);
  const [dbExchanges, setDbExchanges] = useState<
    {
      query: string;
      answer: string;
      sources: AskDatabaseSource[];
      scope?: string | null;
    }[]
  >([]);
  const dbEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    dbEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [dbExchanges]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!inputRef.current) return;
    const text = inputRef.current.value.trim();
    if (!text) return;

    setDbBusy(true);
    setDbExchanges((prev) => [
      ...prev,
      {
        query: text,
        answer: "",
        sources: [],
        scope: null,
      },
    ]);
    inputRef.current.value = "";
    setHasText(false);
    try {
      const res = await askDatabase(text, {
        scope_path: useScope ? currentPath : undefined,
      });
      setDbExchanges((prev) => {
        const next = [...prev];
        const idx = next.length - 1;
        next[idx] = {
          query: text,
          answer: res.answer,
          sources: res.sources,
          scope: res.scope,
        };
        return next;
      });
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : String(err);
      setDbExchanges((prev) => {
        const next = [...prev];
        const idx = next.length - 1;
        next[idx] = { ...next[idx], answer: `Error: ${message}` };
        return next;
      });
    } finally {
      setDbBusy(false);
      // Refocus after submit completes
      setTimeout(() => {
        inputRef.current?.focus();
      }, 50);
    }
  };

  const submitDisabled = dbBusy || !hasText;

  return (
    <aside className="ai-sidebar">


      <div className="chat-history ai-rag-history">
        {dbExchanges.length === 0 ? (
          <div className="ai-rag-hint-container">
            <p className="ai-rag-hint-title">Ask Your Library</p>
            <p className="ai-rag-hint-desc">
              Ask questions or find insights about the files and folders in your library.
            </p>
          </div>
        ) : (
          dbExchanges.map((ex, i) => (
            <div key={i} className="ai-rag-exchange">
              <div className="chat-bubble user">{ex.query}</div>
              {ex.scope && (
                <div className="ai-rag-scope-tag">
                  Scope: <code>{ex.scope}</code>
                </div>
              )}
              <div className="chat-bubble ai">
                {(() => {
                  let answer = ex.answer.replace(/<thought>[\s\S]*?(?:<\/thought>|$)/gi, "").trim();
                  answer = answer.replace(/^(Answer:\s*)+/i, "").trim();

                  if (!answer && i === dbExchanges.length - 1 && dbBusy) {
                    answer = "Thinking and preparing answer...";
                  }

                  return <div className="message-content">{answer}</div>;
                })()}
              </div>
              {(() => {
                const norm = (p: string) => p.replace(/\\/g, '/').toLowerCase();
                const uniqueSources = ex.sources.filter(
                  (s, idx, self) => self.findIndex((t) => norm(t.path) === norm(s.path)) === idx
                );
                if (uniqueSources.length === 0) return null;
                return (
                  <div className="ai-rag-sources">
                    <div className="ai-rag-sources-title">Sources</div>
                    <ul>
                      {uniqueSources.map((s) => (
                        <li key={s.rank} className="ai-rag-source-item">
                          <button
                            type="button"
                            className="ai-rag-source-link"
                            title={s.path}
                            onClick={() =>
                              openFile(s.path, s.page).catch(() => {/* ignore */ })
                            }
                          >
                            <FileText size={12} />
                            <span className="ai-rag-source-rank">[{s.rank}]</span>
                            <span className="ai-rag-source-title">
                              {s.title || s.path.split(/[/\\]/).pop()}
                            </span>
                            {s.page && s.path.toLowerCase().endsWith(".pdf") && (
                              <span className="ai-rag-source-domain" style={{ marginLeft: "4px" }}>
                                Page {s.page}
                              </span>
                            )}
                            {s.domain && (
                              <span className="ai-rag-source-domain">
                                {s.domain}
                              </span>
                            )}
                          </button>
                        </li>
                      ))}
                    </ul>
                  </div>
                );
              })()}
            </div>
          ))
        )}
        <div ref={dbEndRef} />
      </div>

      <div className="ai-rag-scope-area">
        <button
          type="button"
          className={`ai-rag-scope-btn ${!useScope ? "active" : ""}`}
          onClick={() => setUseScope(false)}
        >
          <span>Full Library</span>
        </button>
        <button
          type="button"
          className={`ai-rag-scope-btn ${useScope ? "active" : ""}`}
          onClick={() => setUseScope(true)}
          disabled={!currentPath}
          title={currentPath || "No folder open"}
        >
          <span className="ai-rag-scope-text">
            {currentPath ? currentPath.split(/[/\\]/).pop() : "This Folder"}
          </span>
        </button>
      </div>

      <div className="ai-chat-input-area">
        <form onSubmit={handleSubmit} className="ai-chat-form">
          <input
            ref={inputRef}
            type="text"
            className="ai-chat-input"
            placeholder="Ask about your files..."
            onChange={() => setHasText(!!inputRef.current?.value.trim())}
            disabled={dbBusy}
            autoFocus
          />
          <button
            type="submit"
            className="ai-chat-send"
            disabled={submitDisabled}
            title="Ask"
          >
            <Send size={16} />
          </button>
        </form>
      </div>
    </aside>
  );
}
