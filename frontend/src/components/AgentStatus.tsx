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

export function AgentStatus({ trace }: { trace: TraceItem[] }) {
  const done = new Set(trace.map((t) => t.agent));

  return (
    <ul className="status-list">
      {PIPELINE.map((agent) => (
        <li key={agent}>
          <span>{agent}</span>
          <span className={done.has(agent) ? "ok" : "pending"}>
            {done.has(agent) ? "done" : "idle"}
          </span>
        </li>
      ))}
    </ul>
  );
}