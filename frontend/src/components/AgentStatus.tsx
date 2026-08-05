"use client";

type TraceItem = { agent: string; detail: string; status: string };

const PIPELINE = [
  "VisionAgent",
  "GraphAgent",
  "PlannerAgent",
  "GeometryAgent",
  "ValidationAgent",
  "ExportAgent",
];

function normalizeStatus(status: string | undefined): "ok" | "warn" | "error" | "skip" | "idle" {
  const s = (status || "").toLowerCase();
  if (s === "ok" || s === "done" || s === "completed") return "ok";
  if (s === "warn" || s === "warning") return "warn";
  if (s === "error" || s === "failed" || s === "fail") return "error";
  if (s === "skip" || s === "skipped") return "skip";
  if (s === "start" || s === "running") return "warn";
  return "idle";
}

function statusLabel(kind: "ok" | "warn" | "error" | "skip" | "idle"): string {
  if (kind === "ok") return "ok";
  if (kind === "warn") return "warn";
  if (kind === "error") return "fail";
  if (kind === "skip") return "skip";
  return "idle";
}

/** Merge analyze + generate traces (generate overwrites; no synthetic skip rows). */
export function mergeAgentTraces(
  analyzeTrace: TraceItem[] = [],
  generateTrace: TraceItem[] = []
): TraceItem[] {
  const byAgent = new Map<string, TraceItem>();
  for (const item of analyzeTrace) byAgent.set(item.agent, item);
  for (const item of generateTrace) byAgent.set(item.agent, item);

  const rows: TraceItem[] = [];
  for (const agent of PIPELINE) {
    rows.push(
      byAgent.get(agent) || {
        agent,
        detail: "not run yet",
        status: "idle",
      }
    );
  }
  for (const [agent, item] of byAgent) {
    if (!PIPELINE.includes(agent)) rows.push(item);
  }
  return rows;
}

export function AgentStatus({ trace }: { trace: TraceItem[] }) {
  const rows = mergeAgentTraces([], trace);

  return (
    <ul className="status-list">
      {rows.map((item) => {
        const kind = normalizeStatus(item.status);
        return (
          <li key={item.agent} title={item.detail || undefined}>
            <span className="status-agent">
              <strong>{item.agent}</strong>
              {item.detail ? <small>{item.detail}</small> : null}
            </span>
            <span className={kind}>{statusLabel(kind)}</span>
          </li>
        );
      })}
    </ul>
  );
}
