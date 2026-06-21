export interface FileItem {
  name: string;
  path: string;
  is_directory: boolean;
  size: number;
  modified: number;
  is_indexed?: boolean;
  summary?: string;
  score?: number;
  snippet?: string;
  domain?: string;
}

/** Represents a single message in the AI chat/activity log. */
export interface Message {
  role: "user" | "ai" | "system";
  content: string;
}

export interface ListResponse {
  path: string;
  items: FileItem[];
}

export interface DeleteRequest {
  paths: string[];
}

export interface DeleteResponse {
  deleted: string[];
  errors: { path: string; error: string }[];
}

export interface MoveRequest {
  sources: string[];
  destination: string;
}

export interface MoveResponse {
  moved: { from: string; to: string }[];
  errors: { path: string; error: string }[];
}

export interface RenameRequest {
  path: string;
  new_name: string;
}

export interface RenameResponse {
  old_path: string;
  new_path: string;
}

export interface CreateFolderRequest {
  path: string;
  name: string;
}

export interface CreateFolderResponse {
  path: string;
}

// ── Organize / AI ────────────────────────────────────────────────

export type OrganizeMode = "clustering" | "preferred_names";

export interface OrganizeAnalyzeResponse {
  job_id: string;
  status?: string;
  categories?: Record<string, string[]>;
  unmatched?: string[];
  confidence?: Record<string, number>;
  mode?: OrganizeMode;
  epsilon?: number | null;
}

export interface OrganizeProgress {
  stage: string;
  percent: number;
  message: string;
  ts: number;
}

export interface OrganizeExecuteResponse {
  status: string;
  moved: number;
  errors: { file: string; error: string }[];
}

// ── RAG (ask-database) ────────────────────────────────────────────

export interface AskDatabaseSource {
  rank: number;
  path: string;
  score: number;
  title?: string;
  domain?: string | null;
  page?: number;
}

export interface AskDatabaseResponse {
  answer: string;
  sources: AskDatabaseSource[];
  scope: string | null;
}

export interface SearchResponse {
  results: FileItem[];
}

