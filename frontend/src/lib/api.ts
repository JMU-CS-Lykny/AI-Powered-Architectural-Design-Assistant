const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000/api/v1";

function formatApiError(text: string, statusText: string): string {
  const trimmed = (text || "").trim();
  if (!trimmed) return statusText || "Request failed";
  try {
    const data = JSON.parse(trimmed) as { detail?: unknown; message?: unknown };
    if (typeof data.detail === "string") return data.detail;
    if (typeof data.message === "string") return data.message;
    if (Array.isArray(data.detail)) {
      return data.detail
        .map((item) =>
          typeof item === "object" && item && "msg" in item
            ? String((item as { msg: unknown }).msg)
            : JSON.stringify(item)
        )
        .join("; ");
    }
  } catch {
    // not JSON
  }
  if (trimmed.startsWith("<!") || trimmed.includes("<html")) {
    return statusText || "Request failed";
  }
  return trimmed.length > 280 ? `${trimmed.slice(0, 280)}…` : trimmed;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(formatApiError(text, res.statusText));
  }
  return res.json() as Promise<T>;
}

export type UploadResponse = {
  file_id: string;
  filename: string;
  content_type: string;
  path: string;
  size_bytes: number;
};

export type Detection = {
  label: string;
  confidence: number;
  bbox: { x1: number; y1: number; x2: number; y2: number };
  attributes?: Record<string, unknown>;
};

export type AnalyzeResponse = {
  job_id: string;
  status: string;
  file_id: string;
  rooms: Detection[];
  walls: Detection[];
  doors: Detection[];
  windows: Detection[];
  cars: Detection[];
  pools: Detection[];
  furniture: Detection[];
  ocr_texts: Array<Record<string, unknown>>;
  scene_graph: SceneGraph | null;
  gnn_predictions: Record<string, unknown> | null;
  agent_trace: Array<{ agent: string; detail: string; status: string }>;
  messages: string[];
};

export type SceneGraph = {
  file_id: string;
  nodes: Array<{
    id: string;
    type: string;
    label: string;
    features: Record<string, unknown>;
    geometry: Record<string, unknown>;
  }>;
  edges: Array<{
    source: string;
    target: string;
    relation: string;
    weight: number;
  }>;
  networkx_stats?: Record<string, unknown>;
};

export type ParsedRequirements = {
  raw?: string;
  bedroom_count?: number | null;
  area_sqm?: number | null;
  open_kitchen?: boolean;
  improve_lighting?: boolean;
  optimize_layout?: boolean;
  add_bedroom?: boolean;
  intents?: string[];
};

export type GenerateResponse = {
  job_id: string;
  prompt: string;
  plan: string;
  optimizations: string[];
  updated_scene_graph: SceneGraph | null;
  validation: Record<string, unknown> | null;
  agent_trace: Array<{ agent: string; detail: string; status: string }>;
  export_ready: boolean;
  parsed_requirements?: ParsedRequirements | null;
};

export type ExportResponse = {
  file_id: string;
  format: string;
  path: string;
  download_url: string;
};

export async function uploadImage(file: File): Promise<UploadResponse> {
  const body = new FormData();
  body.append("file", file);
  return request<UploadResponse>("/upload/image", { method: "POST", body });
}

export async function analyze(
  fileId: string,
  runAgents = true,
  requirements = ""
): Promise<AnalyzeResponse> {
  return request<AnalyzeResponse>("/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      file_id: fileId,
      requirements,
      run_ocr: true,
      run_gnn: true,
      run_agents: runAgents,
    }),
  });
}

export async function generate(
  fileId: string,
  prompt: string,
  sceneGraph?: SceneGraph | null,
  requirements = ""
): Promise<GenerateResponse> {
  return request<GenerateResponse>("/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      file_id: fileId,
      prompt,
      requirements,
      scene_graph: sceneGraph,
      use_agents: true,
    }),
  });
}

export async function exportSvg(
  fileId: string,
  sceneGraph?: SceneGraph | null
): Promise<ExportResponse> {
  return request<ExportResponse>("/export/svg", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ file_id: fileId, scene_graph: sceneGraph, format: "svg" }),
  });
}

export function downloadUrl(path: string): string {
  if (path.startsWith("http")) return path;
  const base = API_URL.replace(/\/api\/v1$/, "");
  return `${base}${path.startsWith("/") ? path : `/${path}`}`;
}
