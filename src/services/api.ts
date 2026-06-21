import type {
  ListResponse,
  DeleteRequest,
  DeleteResponse,
  MoveRequest,
  MoveResponse,
  RenameRequest,
  RenameResponse,
  CreateFolderRequest,
  CreateFolderResponse,
  OrganizeAnalyzeResponse,
  OrganizeProgress,
  OrganizeExecuteResponse,
  AskDatabaseResponse,
} from "../types";

const BASE_URL = "http://localhost:8000/api";

/** Generic fetch wrapper — throws a descriptive Error on non-OK responses. */
async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, options);
  if (!res.ok) {
    const errData = await res.json().catch(() => ({ detail: res.statusText }));
    const error = new Error(errData.detail || "Request failed") as any;
    error.status = res.status;
    throw error;
  }
  return res.json();
}

/** Helper for JSON POST requests, reducing boilerplate across all endpoints. */
function postJson<T>(endpoint: string, body: unknown): Promise<T> {
  return request<T>(`${BASE_URL}${endpoint}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

/** Fetch the contents of a directory (or drive list if path is empty). */
export function listFiles(path: string): Promise<ListResponse> {
  const params = path ? `?path=${encodeURIComponent(path)}` : "";
  return request<ListResponse>(`${BASE_URL}/files${params}`);
}

/** Delete one or more files / folders by their paths. */
export function deleteFiles(paths: string[]): Promise<DeleteResponse> {
  return postJson<DeleteResponse>("/files/delete", { paths } as DeleteRequest);
}

/** Move one or more files / folders to a destination directory. */
export function moveFiles(sources: string[], destination: string): Promise<MoveResponse> {
  return postJson<MoveResponse>("/files/move", { sources, destination } as MoveRequest);
}

/** Rename a single file or folder. */
export function renameFile(path: string, new_name: string): Promise<RenameResponse> {
  return postJson<RenameResponse>("/files/rename", { path, new_name } as RenameRequest);
}

/** Create a new folder inside the given parent path. */
export function createFolder(path: string, name: string): Promise<CreateFolderResponse> {
  return postJson<CreateFolderResponse>("/files/create-folder", { path, name } as CreateFolderRequest);
}

/** Return the current user's home directory path. */
export function getUserHome(): Promise<{ home: string }> {
  return request<{ home: string }>(`${BASE_URL}/user-home`);
}

/** Open a file or folder using the host OS's default application. */
export function openFile(path: string, page?: number): Promise<{ status: string }> {
  return postJson<{ status: string }>("/files/open", { path, page });
}

/** Send a free-form prompt to the AI assistant. */
export function askAI(prompt: string, ai_model: string = "gemini"): Promise<{ response: string }> {
  return postJson<{ response: string }>("/ai/ask", { prompt, ai_model });
}

/** Analyze a folder and receive AI-proposed category groupings (read-only). */
export function analyzeFolder(
  path: string,
  ai_model: string = "local",
  preferred_names: string[] = [],
  signal?: AbortSignal,
  job_id?: string,
  scan_only: boolean = false,
  min_folder_size: number = 1,
): Promise<OrganizeAnalyzeResponse> {
  return request<OrganizeAnalyzeResponse>(`${BASE_URL}/ai/organize-folder/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path, ai_model, preferred_names, job_id, scan_only, min_folder_size }),
    signal,
  });
}

/** Poll progress for an in-flight analyze job. */
export function getOrganizeProgress(job_id: string, signal?: AbortSignal): Promise<OrganizeProgress> {
  const params = `?job_id=${encodeURIComponent(job_id)}`;
  return request<OrganizeProgress>(`${BASE_URL}/ai/organize-folder/progress${params}`, { signal });
}

/** Cancel an in-flight analyze job. */
export function cancelOrganize(job_id: string): Promise<{ status: string; message: string }> {
  const params = `?job_id=${encodeURIComponent(job_id)}`;
  return request<{ status: string; message: string }>(`${BASE_URL}/ai/organize-folder/cancel${params}`, {
    method: "POST",
  });
}

/** Fetch the final result of a completed analysis job. */
export function getOrganizeResult(jobId: string): Promise<any> {
  return request<any>(`${BASE_URL}/ai/organize-folder/result?job_id=${encodeURIComponent(jobId)}`);
}

/** Execute an approved organization plan — create subfolders and move files. */
export function executeFolderOrganize(
  path: string,
  categories: Record<string, string[]>,
): Promise<OrganizeExecuteResponse> {
  return postJson<OrganizeExecuteResponse>("/ai/organize-folder/execute", { path, categories });
}

/** Check if the local AI model is currently loaded in memory. */
export function getAIStatus(): Promise<{
  local_model_loaded: boolean;
  harrier_loaded?: boolean;
  harrier_model?: string;
  indexed_files?: number;
}> {
  return request<{
    local_model_loaded: boolean;
    harrier_loaded?: boolean;
    harrier_model?: string;
    indexed_files?: number;
  }>(`${BASE_URL}/ai/status`);
}

/** Ask a free-form question against the indexed file library (RAG). */
export function askDatabase(
  query: string,
  options?: { scope_path?: string; top_k?: number },
): Promise<AskDatabaseResponse> {
  return postJson<AskDatabaseResponse>("/ai/ask-database", {
    query,
    scope_path: options?.scope_path ?? null,
    top_k: options?.top_k ?? 6,
  });
}

/** Clear the local vector database (debug/test only). */
export function clearDatabase(): Promise<{ status: string; message: string }> {
  return postJson<{ status: string; message: string }>("/ai/debug/clear-database", {});
}

/** Propose smart renames for files in a directory or a specific selection. */
export function proposeRename(path: string, paths?: string[]): Promise<{ proposals: any[] }> {
  return postJson<{ proposals: any[] }>("/ai/rename/propose", { path, paths });
}

/** Execute a list of approved smart renames. */
export function executeRename(proposals: any[]): Promise<any> {
  return postJson<any>("/ai/rename/execute", { proposals });
}


/** Perform a live semantic (hybrid) search. */
export function semanticSearch(query: string, scope_path?: string): Promise<{ results: any[] }> {
  return postJson<{ results: any[] }>("/ai/search", { query, scope_path });
}

/** Parse intent and apply smart filters. */
export function smartFilter(
  query: string,
  scope_path?: string,
  signal?: AbortSignal,
): Promise<{ filters: any; semantic_results: any[] }> {
  return request<{ filters: any; semantic_results: any[] }>(`${BASE_URL}/ai/smart-filter`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, scope_path }),
    signal,
  });
}

