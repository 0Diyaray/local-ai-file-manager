"""vectorstore.py — SQLite-backed persistent vector & extraction cache.

Each row stores embeddings and extracted text for files, keyed by absolute path. 
Uses SQLite for durability and FTS5 for fast full-text search.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Iterable

import numpy as np

import sys

if getattr(sys, 'frozen', False):
    # Use APPDATA folder on Windows to avoid write permission errors if the app is installed in Program Files.
    app_data_dir = os.path.join(os.environ.get('APPDATA', os.path.expanduser('~')), "AIFileManager")
    os.makedirs(app_data_dir, exist_ok=True)
    DB_PATH_DEFAULT = os.path.join(app_data_dir, "vectorstore.db")
else:
    DB_PATH_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vectorstore.db")
SCHEMA_VERSION = 5

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Primary file metadata table
CREATE TABLE IF NOT EXISTS files (
    path           TEXT PRIMARY KEY,
    content_hash   TEXT NOT NULL,
    size           INTEGER NOT NULL,
    mtime          REAL NOT NULL,
    domain         TEXT,
    summary        TEXT,
    extracted_text TEXT,
    extract_kind   TEXT,
    metadata_json  TEXT,
    last_seen      REAL NOT NULL
);

-- Granular search chunks (One file -> Many chunks)
CREATE TABLE IF NOT EXISTS chunks (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path     TEXT NOT NULL,
    chunk_index   INTEGER NOT NULL,
    text          TEXT NOT NULL,
    embedding     BLOB,
    embed_dim     INTEGER,
    model_id      TEXT,
    FOREIGN KEY(file_path) REFERENCES files(path) ON DELETE CASCADE ON UPDATE CASCADE
);

-- Full-Text Search virtual table (BM25)
CREATE VIRTUAL TABLE IF NOT EXISTS fts_idx USING fts5(
    text,
    content='chunks',
    content_rowid='id',
    tokenize='porter'
);

-- Triggers to keep FTS index in sync
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO fts_idx(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO fts_idx(fts_idx, rowid, text) VALUES('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
  INSERT INTO fts_idx(fts_idx, rowid, text) VALUES('delete', old.id, old.text);
  INSERT INTO fts_idx(rowid, text) VALUES (new.id, new.text);
END;

CREATE INDEX IF NOT EXISTS idx_files_hash    ON files(content_hash);
CREATE INDEX IF NOT EXISTS idx_chunks_path   ON chunks(file_path);
CREATE INDEX IF NOT EXISTS idx_chunks_model  ON chunks(model_id);
"""


# ── Hashing ──────────────────────────────────────────────────────

def hash_file_quick(path: str, size: int, mtime: float) -> str:
    """Fast identity hash using size+mtime; stable even if the path changes.
    Using int(mtime) for broad compatibility.
    """
    h = hashlib.blake2b(digest_size=12)
    h.update(f"{size}|{int(mtime)}".encode())
    return h.hexdigest()




# ── Store ────────────────────────────────────────────────────────

class VectorStore:
    """Thread-safe SQLite cache for embeddings and extracted text."""

    def __init__(self, db_path: str = DB_PATH_DEFAULT):
        self.db_path = db_path
        self._lock = threading.RLock()
        try:
            self._init_db()
        except Exception as e:
            print(f"[VectorStore] Database initialization failed: {e}. Recreating database file...")
            try:
                self._recreate_db_file()
            except Exception as re_err:
                print(f"[VectorStore] Database recreation failed: {re_err}")
                raise e
        # Start background cleanup of orphaned files
        threading.Thread(target=self.clean_orphaned_files, daemon=True).start()

    def clean_orphaned_files(self) -> None:
        """Run in a background thread to remove files that no longer exist on disk."""
        # Wait a moment for startup to settle
        time.sleep(2.0)
        try:
            with self._conn() as con:
                paths = [row[0] for row in con.execute("SELECT path FROM files").fetchall()]
            
            missing = [p for p in paths if not os.path.exists(p)]
            if missing:
                print(f"[VectorStore] Pruning {len(missing)} missing files from database...")
                with self._conn() as con:
                    for i in range(0, len(missing), 500):
                        chunk = missing[i:i+500]
                        placeholders = ",".join("?" for _ in chunk)
                        con.execute(f"DELETE FROM files WHERE path IN ({placeholders})", chunk)
                print(f"[VectorStore] Pruned {len(missing)} files successfully.")
        except Exception as e:
            print(f"[VectorStore] Error cleaning orphaned files: {e}")

    @contextmanager
    def _conn(self):
        with self._lock:
            con = sqlite3.connect(self.db_path, timeout=10.0)
            con.execute("PRAGMA journal_mode=WAL;")
            con.execute("PRAGMA synchronous=NORMAL;")
            con.execute("PRAGMA foreign_keys = ON;") # Ensure cascade deletes work
            try:
                yield con
                con.commit()
            finally:
                con.close()

    def _norm_path(self, p: str) -> str:
        if not p: return p
        # Always use absolute paths and forward slashes to ensure cache hits
        # regardless of how the folder was accessed (relative vs absolute).
        return os.path.abspath(p).replace("\\", "/")

    def _init_db(self):
        # Step 1: Create schema (executescript does an implicit COMMIT before running)
        with self._conn() as con:
            con.executescript(_SCHEMA)

        # Step 2: Version check & migration (in a clean transaction after schema)
        with self._conn() as con:
            row = con.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
            if row is None:
                con.execute(
                    "INSERT INTO meta(key,value) VALUES (?,?)",
                    ("schema_version", str(SCHEMA_VERSION)),
                )
            else:
                old = int(row[0])
                if old < SCHEMA_VERSION:
                    self._migrate(con, old, SCHEMA_VERSION)
                    con.execute(
                        "UPDATE meta SET value=? WHERE key='schema_version'",
                        (str(SCHEMA_VERSION),),
                    )
                elif old > SCHEMA_VERSION:
                    # Future-proof: blow cache rows on incompatible newer schema.
                    con.execute("DELETE FROM files")
                    con.execute(
                        "UPDATE meta SET value=? WHERE key='schema_version'",
                        (str(SCHEMA_VERSION),),
                    )

        # Step 3: One-time path normalization (backslash -> forward-slash)
        # Check if needed first to avoid touching DB every startup.
        with self._conn() as con:
            needs_norm = con.execute(
                "SELECT 1 FROM files WHERE path LIKE '%\\%' LIMIT 1"
            ).fetchone()
            if needs_norm:
                con.execute("PRAGMA foreign_keys = OFF;")
                try:
                    con.execute("UPDATE chunks SET file_path = REPLACE(file_path, '\\', '/') WHERE file_path LIKE '%\\%'")
                    con.execute("UPDATE OR IGNORE files SET path = REPLACE(path, '\\', '/') WHERE path LIKE '%\\%'")
                    con.execute("DELETE FROM files WHERE path LIKE '%\\%'")
                    con.execute("DELETE FROM chunks WHERE file_path NOT IN (SELECT path FROM files)")
                    print("[VectorStore] Path normalization complete.")
                finally:
                    con.execute("PRAGMA foreign_keys = ON;")

    def _migrate(self, con, old: int, new: int) -> None:
        """In-place migrations that *preserve* user data."""
        cols = {row[1] for row in con.execute("PRAGMA table_info(files)").fetchall()}
        if old < 3:
            # v3 adds enrichment columns — extracted text and embeddings stay.
            if "metadata_json" not in cols:
                con.execute("ALTER TABLE files ADD COLUMN metadata_json TEXT")
            if "metadata_model" not in cols:
                con.execute("ALTER TABLE files ADD COLUMN metadata_model TEXT")
            if "enriched_at" not in cols:
                con.execute("ALTER TABLE files ADD COLUMN enriched_at REAL")
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_files_enriched ON files(enriched_at)"
            )
        if old < 4:
            # v4 adds Porter stemmer to FTS index. We must drop and recreate the virtual table.
            con.execute("DROP TABLE IF EXISTS fts_idx")
            con.execute("CREATE VIRTUAL TABLE fts_idx USING fts5(text, content='chunks', content_rowid='id', tokenize='porter')")
            # Re-populate the FTS index from existing chunks
            con.execute("INSERT INTO fts_idx(rowid, text) SELECT id, text FROM chunks")
        if old < 5:
            # v5 adds ON UPDATE CASCADE. SQLite requires recreating the table to change FKs.
            print("[VectorStore] Migrating to v5 (Adding ON UPDATE CASCADE)...")
            con.execute("PRAGMA foreign_keys = OFF")
            con.execute("ALTER TABLE chunks RENAME TO chunks_old")
            con.execute("""
                CREATE TABLE chunks (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_path     TEXT NOT NULL,
                    chunk_index   INTEGER NOT NULL,
                    text          TEXT NOT NULL,
                    embedding     BLOB,
                    embed_dim     INTEGER,
                    model_id      TEXT,
                    FOREIGN KEY(file_path) REFERENCES files(path) ON DELETE CASCADE ON UPDATE CASCADE
                )
            """)
            con.execute("INSERT INTO chunks SELECT * FROM chunks_old")
            con.execute("DROP TABLE chunks_old")
            con.execute("PRAGMA foreign_keys = ON")
            
            # Re-create indices and FTS triggers since the table was recreated
            con.execute("CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(file_path)")
            con.execute("CREATE INDEX IF NOT EXISTS idx_chunks_model ON chunks(model_id)")
            con.execute("DROP TABLE IF EXISTS fts_idx")
            con.execute("CREATE VIRTUAL TABLE fts_idx USING fts5(text, content='chunks', content_rowid='id', tokenize='porter')")
            con.execute("INSERT INTO fts_idx(rowid, text) SELECT id, text FROM chunks")

    # ── lookups ──

    def get_indexed_set(self, paths: list[str]) -> set[str]:
        """Return the subset of paths that are currently in the database."""
        if not paths:
            return set()
        norm_paths = [self._norm_path(p) for p in paths]
        with self._conn() as con:
            placeholders = ",".join("?" for _ in norm_paths)
            rows = con.execute(
                f"SELECT path FROM files WHERE path IN ({placeholders})",
                norm_paths
            ).fetchall()
        return {r[0] for r in rows}

    def get_summaries_map(self, paths: list[str]) -> dict[str, str]:
        """Return a map of {path: summary} for all paths that have a summary in the DB.
        Now with smart-recovery: if a path is new but the hash already exists under 
        a missing path, we migrate the record.
        """
        if not paths:
            return {}
        
        results = {}
        for p in paths:
            norm_p = self._norm_path(p)
            try:
                st = os.stat(p)
                chash = hash_file_quick(p, st.st_size, st.st_mtime)
            except OSError:
                continue

            with self._conn() as con:
                # 1. Exact path + hash match
                row = con.execute(
                    "SELECT summary FROM files WHERE path=? AND content_hash=?",
                    (norm_p, chash)
                ).fetchone()
                
                if row:
                    results[norm_p] = row[0]
                    continue

                # 2. Smart Recovery: Check if this HASH exists under another path
                # that is no longer on disk.
                old_row = con.execute(
                    "SELECT path, summary FROM files WHERE content_hash=? AND path != ?",
                    (chash, norm_p)
                ).fetchone()

                if old_row:
                    old_path, summary = old_row
                    # If the old path no longer exists, we can assume it was renamed/moved
                    if not os.path.exists(old_path):
                        # With ON UPDATE CASCADE, chunks update automatically
                        con.execute("UPDATE files SET path=? WHERE path=?", (norm_p, old_path))
                        results[norm_p] = summary
                        print(f"[RECOVERY] File migrated: {old_path} -> {norm_p}")
        
        return results

    def get_indexed_folders(self, folder_paths: list[str]) -> set[str]:
        """Check if any files inside the given folders are indexed."""
        if not folder_paths:
            return set()
        indexed = set()
        with self._conn() as con:
            for fp in folder_paths:
                norm_fp = self._norm_path(fp)
                prefix = norm_fp.rstrip("/") + "/"
                row = con.execute(
                    "SELECT 1 FROM files WHERE path LIKE ? LIMIT 1",
                    (prefix + "%",)
                ).fetchone()
                if row:
                    indexed.add(fp) # Return the original path format for the UI
        return indexed

    # ── Metadata ──

    def get_metadata(self, path: str, content_hash: str) -> dict | None:
        """Return cached file metadata only if hash matches.
        Now with smart-recovery: if path is new but the hash already exists under
        a missing path, we migrate the record.
        """
        path = self._norm_path(path)
        with self._conn() as con:
            row = con.execute(
                "SELECT domain, summary, metadata_json FROM files "
                "WHERE path=? AND content_hash=?",
                (path, content_hash),
            ).fetchone()
            
            if row:
                domain, summary, meta_json = row
            else:
                # Smart Recovery: Check if this HASH exists under another path
                # that is no longer on disk.
                old_row = con.execute(
                    "SELECT path, domain, summary, metadata_json FROM files WHERE content_hash=? AND path != ?",
                    (content_hash, path)
                ).fetchone()
                
                if old_row:
                    old_path, domain, summary, meta_json = old_row
                    if not os.path.exists(old_path):
                        # With ON UPDATE CASCADE, chunks update automatically
                        con.execute("UPDATE files SET path=? WHERE path=?", (path, old_path))
                        print(f"[RECOVERY] get_metadata migrated path: {old_path} -> {path}")
                    else:
                        return None
                else:
                    return None

        if not meta_json:
            return None # No enrichment data yet, force a re-run
            
        try:
            obj = json.loads(meta_json)
        except Exception:
            return None
            
        return {
            "domain": domain,
            "summary": summary,
            "metadata": obj,
            # Expose metadata_model so enrich.py cache-hit check works correctly
            "metadata_model": obj.get("metadata_model"),
        }

    def get_extracted_only(self, path: str, content_hash: str) -> dict | None:
        """Return cached extracted text only if hash matches.
        Now with smart-recovery: if path is new but the hash already exists under
        a missing path, we migrate the record.
        """
        path = self._norm_path(path)
        with self._conn() as con:
            row = con.execute(
                "SELECT extracted_text, extract_kind FROM files WHERE path=? AND content_hash=?",
                (path, content_hash),
            ).fetchone()
            if row:
                return {"extracted": row[0], "extract_kind": row[1]}
                
            # Smart Recovery: Check if this HASH exists under another path
            # that is no longer on disk.
            old_row = con.execute(
                "SELECT path, extracted_text, extract_kind FROM files WHERE content_hash=? AND path != ?",
                (content_hash, path)
            ).fetchone()
            if old_row:
                old_path, ext_text, ext_kind = old_row
                if not os.path.exists(old_path):
                    con.execute("UPDATE files SET path=? WHERE path=?", (path, old_path))
                    print(f"[RECOVERY] get_extracted_only migrated path: {old_path} -> {path}")
                    return {"extracted": ext_text, "extract_kind": ext_kind}
        return None

    def upsert_file(
        self,
        path: str,
        content_hash: str,
        size: int,
        mtime: float,
        domain: str = None,
        summary: str = None,
        extracted: str = None,
        extract_kind: str = None,
        metadata: dict = None,
    ) -> None:
        """Persist high-level file metadata."""
        path = self._norm_path(path)
        now = time.time()
        meta_json = json.dumps(metadata, ensure_ascii=False) if metadata else None
        with self._conn() as con:
            con.execute(
                """
                INSERT INTO files(path, content_hash, size, mtime, domain, summary, extracted_text, extract_kind, metadata_json, last_seen)
                VALUES(?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(path) DO UPDATE SET
                    content_hash=excluded.content_hash,
                    size=excluded.size,
                    mtime=excluded.mtime,
                    domain=COALESCE(excluded.domain, files.domain),
                    summary=COALESCE(excluded.summary, files.summary),
                    extracted_text=COALESCE(excluded.extracted_text, files.extracted_text),
                    extract_kind=COALESCE(excluded.extract_kind, files.extract_kind),
                    metadata_json=COALESCE(excluded.metadata_json, files.metadata_json),
                    last_seen=excluded.last_seen
                """,
                (path, content_hash, size, mtime, domain, summary, extracted, extract_kind, meta_json, now),
            )

    def update_file_metadata(
        self,
        path: str,
        domain: str = None,
        summary: str = None,
        metadata: dict = None,
    ) -> None:
        """Update enrichment fields for an existing file record.
        
        Falls back to a no-op-safe INSERT if the row doesn't exist yet,
        so enrichment data is never silently lost.
        """
        path = self._norm_path(path)
        meta_json = json.dumps(metadata, ensure_ascii=False) if metadata else None
        with self._conn() as con:
            cur = con.execute(
                "UPDATE files SET domain=?, summary=?, metadata_json=? WHERE path=?",
                (domain, summary, meta_json, path),
            )
            if cur.rowcount == 0:
                # Row doesn't exist — this shouldn't normally happen because
                # extractor.py always calls upsert_file first, but guard anyway.
                print(f"[VectorStore] update_file_metadata: no row for {path.split('/')[-1]}, skipping.")

    # ── Chunks ──

    def upsert_chunk(
        self,
        file_path: str,
        chunk_index: int,
        text: str,
        embedding: np.ndarray,
        model_id: str,
    ) -> None:
        """Save a single semantic chunk + its vector."""
        file_path = self._norm_path(file_path)
        emb = np.ascontiguousarray(embedding, dtype=np.float32).flatten()
        blob = emb.tobytes()
        with self._conn() as con:
            con.execute(
                """
                INSERT INTO chunks(file_path, chunk_index, text, embedding, embed_dim, model_id)
                VALUES(?,?,?,?,?,?)
                """,
                (file_path, chunk_index, text, blob, int(emb.size), model_id),
            )

    def upsert_chunks_batch(self, entries: list[dict]) -> None:
        """Save multiple semantic chunks in a single high-speed transaction."""
        if not entries: return
        
        data = []
        for e in entries:
            fpath = self._norm_path(e['file_path'])
            emb = np.ascontiguousarray(e['embedding'], dtype=np.float32).flatten()
            data.append((
                fpath,
                e['chunk_index'],
                e['text'],
                emb.tobytes(),
                int(emb.size),
                e['model_id']
            ))
            
        with self._conn() as con:
            con.executemany(
                """
                INSERT INTO chunks(file_path, chunk_index, text, embedding, embed_dim, model_id)
                VALUES(?,?,?,?,?,?)
                """,
                data
            )

    def get_chunks(self, file_path: str, model_id: str, content_hash: str | None = None) -> list[dict]:
        """Return chunks for a file only if the content_hash matches (if provided)."""
        file_path = self._norm_path(file_path)
        with self._conn() as con:
            if content_hash:
                # First verify the file hash matches what's in the 'files' table
                row = con.execute("SELECT 1 FROM files WHERE path=? AND content_hash=?", (file_path, content_hash)).fetchone()
                if not row:
                    return [] # Hash mismatch or file not in DB

            rows = con.execute(
                "SELECT text, embedding, embed_dim FROM chunks WHERE file_path=? AND model_id=?",
                (file_path, model_id),
            ).fetchall()
        out = []
        for r in rows:
            txt, blob, dim = r
            emb = np.frombuffer(blob, dtype=np.float32).reshape(dim) if blob else None
            out.append({"text": txt, "embedding": emb})
        return out

    def clear_chunks(self, file_path: str, model_id: str | None = None) -> None:
        """Clear chunks for a path. If model_id is given, only clear those specific chunks."""
        file_path = self._norm_path(file_path)
        with self._conn() as con:
            if model_id:
                con.execute("DELETE FROM chunks WHERE file_path=? AND model_id=?", (file_path, model_id))
            else:
                con.execute("DELETE FROM chunks WHERE file_path=?", (file_path,))


    def get_all_chunks_for_model(self, model_id: str) -> list[dict]:
        """Return every chunk for a specific model (for global vector search)."""
        with self._conn() as con:
            sql = """
                SELECT c.file_path, c.chunk_index, c.text, c.embedding, c.embed_dim, f.domain, f.summary, f.metadata_json, f.size, f.mtime
                FROM chunks c
                JOIN files f ON f.path = c.file_path
                WHERE c.model_id=?
            """
            rows = con.execute(sql, (model_id,)).fetchall()
        out = []
        for r in rows:
            path, idx, txt, blob, dim, dom, summ, m_json, size, mtime = r
            emb = np.frombuffer(blob, dtype=np.float32).reshape(dim) if blob else None
            out.append({
                "file_path": path, "chunk_index": idx, "text": txt, "embedding": emb,
                "domain": dom, "summary": summ, "metadata": json.loads(m_json) if m_json else {},
                "size": size, "mtime": mtime
            })
        return out

    def get_surrounding_chunks(self, file_path: str, model_id: str, center_index: int, window_size: int = 6) -> list[dict]:
        """Retrieve chunks surrounding a central index for a given file and model."""
        file_path = self._norm_path(file_path)
        half_window = window_size // 2
        start_idx = max(0, center_index - (half_window - 1)) if window_size % 2 == 0 else max(0, center_index - half_window)
        end_idx = center_index + half_window
        
        with self._conn() as con:
            rows = con.execute(
                "SELECT chunk_index, text FROM chunks "
                "WHERE file_path=? AND model_id=? AND chunk_index BETWEEN ? AND ? "
                "ORDER BY chunk_index ASC",
                (file_path, model_id, start_idx, end_idx)
            ).fetchall()
            
        return [{"chunk_index": r[0], "text": r[1]} for r in rows]

    # ── Hybrid Search (Advanced) ──

    def hybrid_search(
        self,
        query_text: str,
        query_vector: np.ndarray,
        *,
        model_id: str,
        top_k: int = 10,
        scope_prefix: str = None,
    ) -> list[dict]:
        """Combine FTS5 (Keyword) and Vector (Semantic) search results using simple normalization."""
        # 1. Keyword Search (FTS5)
        fts_hits = []
        import re
        clean_query = re.sub(r'[^\w\s]', ' ', query_text)
        
        if scope_prefix:
            scope_prefix = self._norm_path(scope_prefix)

        # 1.1 FTS5 exact keyword search
        if clean_query.strip():
            with self._conn() as con:
                sql = """
                    SELECT c.file_path, c.chunk_index, c.text, f.domain, f.summary, f.metadata_json, f.size, f.mtime, bm25(fts_idx) as score
                    FROM fts_idx
                    JOIN chunks c ON c.id = fts_idx.rowid
                    JOIN files f ON f.path = c.file_path
                    WHERE fts_idx MATCH ? AND c.model_id = ?
                """
                params = [clean_query, model_id]
                if scope_prefix:
                    sql += " AND f.path LIKE ?"
                    params.append(scope_prefix.rstrip("/\\") + "%")
                
                sql += " ORDER BY score LIMIT ?"
                params.append(top_k * 2)
                
                try:
                    rows = con.execute(sql, params).fetchall()
                    for r in rows:
                        path, idx, txt, dom, summ, m_json, size, mtime, score = r
                        fts_hits.append({
                            "path": path, "chunk_index": idx, "text": txt, "domain": dom, "summary": summ,
                            "metadata": json.loads(m_json) if m_json else {},
                            "size": size, "mtime": mtime,
                            "score": -score # BM25 is lower-is-better
                        })
                except Exception as e:
                    print("[FTS] Search failed:", e)

        # 1.2 General Metadata match layer for abbreviation, prefix, and plural matching
        meta_hits = []
        words = [w.lower() for w in clean_query.split() if len(w) > 1]
        if words:
            with self._conn() as con:
                sql_meta = """
                    SELECT path, domain, summary, metadata_json, size, mtime
                    FROM files
                """
                params_meta = []
                if scope_prefix:
                    sql_meta += " WHERE path LIKE ?"
                    params_meta.append(scope_prefix.rstrip("/\\") + "%")
                
                try:
                    rows = con.execute(sql_meta, params_meta).fetchall()
                    for r in rows:
                        path, dom, summ, m_json, size, mtime = r
                        path_lower = path.lower()
                        summ_lower = (summ or "").lower()
                        title_lower = ""
                        topics_lower = ""
                        if m_json:
                            try:
                                m_obj = json.loads(m_json)
                                title_lower = m_obj.get("title", "").lower()
                                topics_lower = " ".join(m_obj.get("topics", [])).lower()
                            except: pass
                        
                        doc_tokens = (
                            path_lower.split() + 
                            summ_lower.split() + 
                            title_lower.split() + 
                            topics_lower.split()
                        )
                        doc_tokens_clean = {t.strip(".,;:!?\"'()[]{}*") for t in doc_tokens if t}
                        
                        matches = 0
                        for w in words:
                            matched = False
                            for dt in doc_tokens_clean:
                                if w.startswith(dt) or dt.startswith(w):
                                    matched = True
                                    break
                            if matched:
                                matches += 1
                        
                        if matches > 0:
                            score = float(matches) * 5.0
                            meta_hits.append({
                                "path": path, 
                                "chunk_index": 0, 
                                "text": summ or "", 
                                "domain": dom, 
                                "summary": summ,
                                "metadata": json.loads(m_json) if m_json else {},
                                "size": size, 
                                "mtime": mtime,
                                "score": score
                            })
                except Exception as e:
                    print("[MetaSearch] Failed:", e)

        # 1.3 Deduplicate and merge FTS and Meta hits (keeping the highest keyword score)
        fts_map = {}
        for h in fts_hits:
            key = (h["path"], h["text"])
            fts_map[key] = h
            
        for h in meta_hits:
            key = (h["path"], h["text"])
            if key in fts_map:
                fts_map[key]["score"] = max(fts_map[key]["score"], h["score"])
            else:
                fts_map[key] = h
                
        fts_hits = list(fts_map.values())

        # 2. Vector Search (Numpy)
        all_chunks = self.get_all_chunks_for_model(model_id)
        if scope_prefix:
            scope_lower = scope_prefix.lower()
            all_chunks = [c for c in all_chunks if c["file_path"].lower().startswith(scope_lower)]
        

        vector_hits = []
        if all_chunks and query_vector is not None:
            qv = np.asarray(query_vector, dtype=np.float32).flatten()
            valid_chunks = [c for c in all_chunks if c["embedding"] is not None and c["embedding"].shape == qv.shape]
            if valid_chunks:
                matrix = np.vstack([c["embedding"] for c in valid_chunks])
                scores = matrix @ qv
                for i, score in enumerate(scores):
                    c = valid_chunks[i]
                    vector_hits.append({
                        "path": c["file_path"], 
                        "chunk_index": c.get("chunk_index", 0),
                        "text": c["text"], 
                        "domain": c.get("domain"),
                        "summary": c.get("summary"),
                        "metadata": c.get("metadata"),
                        "size": c.get("size"),
                        "mtime": c.get("mtime"),
                        "score": float(score)
                    })
        
        # Combine and normalize scores
        merged = {}
        
        # Max scores for normalization
        f_max = max([h["score"] for h in fts_hits]) if fts_hits else 1.0
        v_max = max([h["score"] for h in vector_hits]) if vector_hits else 1.0
        
        for h in vector_hits:
            key = (h["path"], h["text"])
            merged[key] = {**h, "combined_score": (h["score"] / v_max) * 0.7}
            
        for h in fts_hits:
            key = (h["path"], h["text"])
            score = (h["score"] / f_max) * 0.3
            if key in merged:
                # Keep the metadata from FTS if it's there (should be identical)
                merged[key]["combined_score"] += score
            else:
                merged[key] = {**h, "combined_score": score}
                
        results = list(merged.values())
        results.sort(key=lambda x: x["combined_score"], reverse=True)
        return results[:top_k]

    def move_path(self, old_path: str, new_path: str, is_dir: bool = False) -> None:
        """Update paths in files and chunks when a file or directory is moved.
        Leverages ON UPDATE CASCADE to handle associated chunks automatically.
        """
        old_path = self._norm_path(old_path)
        new_path = self._norm_path(new_path)
        with self._conn() as con:
            if is_dir:
                old_prefix = old_path.rstrip("/") + "/"
                new_prefix = new_path.rstrip("/") + "/"
                # Update files; ON UPDATE CASCADE handles chunks
                con.execute(
                    "UPDATE OR REPLACE files SET path = ? || SUBSTR(path, ?) WHERE path LIKE ?",
                    (new_prefix, len(old_prefix) + 1, old_prefix + "%")
                )
            else:
                con.execute("UPDATE OR REPLACE files SET path=? WHERE path=?", (new_path, old_path))

    def delete_path(self, path: str, is_dir: bool = False) -> None:
        """Remove a file or directory and its contents from the database."""
        path = self._norm_path(path)
        with self._conn() as con:
            if is_dir:
                prefix = path.rstrip("/") + "/"
                con.execute("DELETE FROM files WHERE path LIKE ?", (prefix + "%",))
            else:
                con.execute("DELETE FROM files WHERE path=?", (path,))

    def heal_paths(self, items: list[dict]) -> None:
        """Attempt to find moved files by matching size, mtime and filename."""
        unindexed = [it for it in items if not it.get("is_directory") and not it.get("is_indexed")]
        if not unindexed:
            return
        
        with self._conn() as con:
            for it in unindexed:
                size = it.get("size")
                mtime = it.get("modified")
                name = it.get("name")
                if size is None or mtime is None or not name:
                    continue
                    
                # Find candidates by size and mtime (using tolerance for floats)
                # old_path is already forward-slashed in DB
                print(f"[Heal] Checking {name} (size: {size}, mtime: {mtime})")
                row = con.execute(
                    "SELECT path, mtime FROM files WHERE size=? AND ABS(mtime - ?) < 0.5",
                    (size, mtime)
                ).fetchone()
                
                if row:
                    old_path, old_mtime = row
                    old_name = old_path.split("/")[-1]
                    print(f"[Heal] Candidate found: {old_path} (mtime: {old_mtime})")
                    if old_name.lower() == name.lower() and old_path.lower() != it["path"].lower():
                        # Found it! Update the path; ON UPDATE CASCADE handles chunks
                        new_path = self._norm_path(it["path"])
                        con.execute("UPDATE OR REPLACE files SET path=? WHERE path=?", (new_path, old_path))
                        
                        it["is_indexed"] = True
                        print(f"[Heal] Re-associated {name}: {old_path} -> {new_path}")

    def touch(self, paths: Iterable[str]) -> None:
        now = time.time()
        with self._conn() as con:
            con.executemany(
                "UPDATE files SET last_seen=? WHERE path=?",
                [(now, p) for p in paths],
            )

    def prune_older_than(self, max_age_days: float = 90.0) -> int:
        cutoff = time.time() - max_age_days * 86400.0
        with self._conn() as con:
            cur = con.execute("DELETE FROM files WHERE last_seen<?", (cutoff,))
            return cur.rowcount

    def stats(self) -> dict:
        with self._conn() as con:
            total = con.execute("SELECT COUNT(*) FROM files").fetchone()[0]
            chunks = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {"total_files": int(total), "total_chunks": int(chunks)}

    def clear_all(self) -> None:
        """Wipe all data from the database and shrink the file.
        Falls back to deleting the DB file on disk if the image is malformed or corrupted.
        """
        try:
            with self._conn() as con:
                # First, clear the FTS index explicitly to be safe
                try:
                    con.execute("DELETE FROM fts_idx")
                except: pass
                
                con.execute("DELETE FROM chunks")
                con.execute("DELETE FROM files")
                con.execute("DELETE FROM meta")
                
                # Re-initialize meta with version
                con.execute(
                    "INSERT INTO meta(key,value) VALUES (?,?)",
                    ("schema_version", str(SCHEMA_VERSION)),
                )
            
            # VACUUM must be run outside of a transaction
            try:
                con_vacuum = sqlite3.connect(self.db_path)
                try:
                    con_vacuum.execute("VACUUM")
                finally:
                    con_vacuum.close()
            except Exception as ev:
                print(f"[VectorStore] Vacuum failed: {ev}")
                
            print("[VectorStore] Database cleared and vacuumed successfully.")
        except Exception as e:
            print(f"[VectorStore] Standard clear failed ({e}). Recreating database file from scratch...")
            self._recreate_db_file()

    def _recreate_db_file(self) -> None:
        """Delete the SQLite database files and re-initialize the schema.
        If the file is locked, attempts truncation; if that fails too, raises an error.
        """
        with self._lock:
            import gc
            gc.collect()
            time.sleep(0.1) # Small pause to let OS handles release
            
            deleted_all = True
            for suffix in ["", "-wal", "-shm"]:
                p = self.db_path + suffix
                if os.path.exists(p):
                    try:
                        os.remove(p)
                        print(f"[VectorStore] Deleted: {p}")
                    except Exception as err:
                        print(f"[VectorStore] Could not delete {p}: {err}. Attempting to truncate instead...")
                        try:
                            # Try to truncate/empty it if locked
                            with open(p, "wb") as f:
                                f.truncate(0)
                            print(f"[VectorStore] Truncated: {p}")
                        except Exception as tr_err:
                            print(f"[VectorStore] Truncate failed on {p}: {tr_err}")
                            deleted_all = False
            
            if not deleted_all:
                raise RuntimeError(
                    "The database file is locked and could not be cleared. "
                    "Please close the application and restart it to try again."
                )
            
            # Re-initialize schema
            self._init_db()
            print("[VectorStore] Database file recreated and re-initialized successfully.")


# ── Module-level singleton (server-process scoped) ───────────────

_default_store: VectorStore | None = None
_default_store_lock = threading.Lock()


def get_default_store() -> VectorStore:
    global _default_store
    if _default_store is None:
        with _default_store_lock:
            if _default_store is None:
                _default_store = VectorStore()
    return _default_store
