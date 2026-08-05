"use client";

import { useEffect, useMemo, useState } from "react";
import { AgentStatus, mergeAgentTraces } from "@/components/AgentStatus";
import { SceneGraphView } from "@/components/SceneGraphView";
import { SvgPreview } from "@/components/SvgPreview";
import { ThreePreview } from "@/components/ThreePreview";
import {
  analyze,
  downloadUrl,
  exportSvg,
  generate,
  uploadImage,
  type AnalyzeResponse,
  type GenerateResponse,
  type ParsedRequirements,
  type SceneGraph,
} from "@/lib/api";

function cleanUserText(text: string): string {
  if (!text) return "";
  let cleaned = text
    .replace(/<[^>]+>/g, " ")
    .replace(/&quot;/g, '"')
    .replace(/&amp;/g, "&")
    .replace(/\u00a0/g, " ");
  const quoted = [...cleaned.matchAll(/["“”]([^"“”]{8,})["“”]/g)].map((m) => m[1].trim());
  if (quoted.length) {
    const candidate = quoted.reduce((a, b) => (b.length > a.length ? b : a));
    if (/[A-Za-zÀ-ỹ]/.test(candidate)) return candidate.replace(/\s+/g, " ").trim();
  }
  return cleaned.replace(/\s+/g, " ").trim();
}

function summarizeParsed(parsed: ParsedRequirements | null | undefined): string {
  if (!parsed) return "";
  const parts: string[] = [];
  if (parsed.bedroom_count != null) parts.push(`${parsed.bedroom_count} bedrooms`);
  if (typeof parsed.area_sqm === "number") parts.push(`${parsed.area_sqm} m²`);
  if (parsed.open_kitchen) parts.push("open kitchen");
  if (parsed.improve_lighting) parts.push("improve lighting");
  if (parsed.add_bedroom) parts.push("add bedroom");
  if (parsed.optimize_layout) parts.push("optimize layout");
  if (parsed.intents?.length) parts.push(`intents: ${parsed.intents.join(", ")}`);
  return parts.length ? `Parsed requirements: ${parts.join(" · ")}` : "";
}

export default function HomePage() {
  const [file, setFile] = useState<File | null>(null);
  const [fileInputKey, setFileInputKey] = useState(0);
  const [analyzedFileKey, setAnalyzedFileKey] = useState<string | null>(null);
  const [requirements, setRequirements] = useState("");
  const [designPrompt, setDesignPrompt] = useState("Optimize this floor plan");
  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null);
  const [generation, setGeneration] = useState<GenerateResponse | null>(null);
  const [svgUrl, setSvgUrl] = useState<string | null>(null);
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fileKey = file ? `${file.name}:${file.size}:${file.lastModified}` : null;

  // Local object URL so 3D can texture-map the exact upload (no CORS)
  useEffect(() => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    setImageUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  const resolvedPrompt =
    cleanUserText(designPrompt) || designPrompt.trim();
  const resolvedRequirements = cleanUserText(requirements);
  const canAnalyze = Boolean(file && resolvedRequirements);
  const canGenerate = Boolean(
    (file || analysis?.scene_graph) && resolvedPrompt && resolvedRequirements
  );

  const graph: SceneGraph | null = useMemo(
    () => generation?.updated_scene_graph || analysis?.scene_graph || null,
    [analysis, generation]
  );

  const counts = useMemo(() => {
    const fromGraph = (type: string) =>
      graph?.nodes?.filter((n) => n.type === type).length ?? 0;
    return {
      rooms: analysis?.rooms?.length || fromGraph("room"),
      walls: analysis?.walls?.length || fromGraph("wall"),
      doors: analysis?.doors?.length || fromGraph("door"),
      windows: analysis?.windows?.length || fromGraph("window"),
      cars: analysis?.cars?.length || fromGraph("car"),
      pools: analysis?.pools?.length || fromGraph("pool"),
      furniture: analysis?.furniture?.length || fromGraph("furniture"),
    };
  }, [analysis, graph]);

  const amenityMetrics = useMemo(() => {
    const items: Array<{ key: string; label: string; value: number }> = [];
    if (counts.cars > 0) items.push({ key: "cars", label: "Cars", value: counts.cars });
    if (counts.pools > 0) items.push({ key: "pools", label: "Pools", value: counts.pools });
    if (counts.furniture > 0)
      items.push({ key: "furniture", label: "Furniture", value: counts.furniture });
    return items;
  }, [counts]);

  const trace = useMemo(
    () => mergeAgentTraces(analysis?.agent_trace || [], generation?.agent_trace || []),
    [analysis, generation]
  );

  const statusText = useMemo(() => {
    if (!analysis && !generation) {
      return "Upload an image, fill required Requirements + Design prompt, then Generate (or Analyze to detect only).";
    }
    const chunks: string[] = [];
    const pipelineLines = trace.map(
      (t) => `[${(t.status || "ok").toUpperCase()}] ${t.agent}: ${t.detail}`
    );
    if (pipelineLines.length) {
      chunks.push("Pipeline:\n" + pipelineLines.join("\n"));
    }
    if (generation?.plan) {
      const failed = (generation.agent_trace || []).some((t) => t.status === "error");
      chunks.push(failed ? "Generate finished with step failures." : "Generate succeeded.");
      const parsedSummary = summarizeParsed(generation.parsed_requirements);
      if (parsedSummary) chunks.push(parsedSummary);
      const opts = (generation.optimizations || []).filter((o) => {
        const t = o.trim().toLowerCase();
        return t && t !== "optimizations:" && !t.startsWith("optimizations");
      });
      const planBody = generation.plan
        .split(/\n+/)
        .filter((ln) => {
          const raw = ln.trim();
          const t = raw.toLowerCase();
          if (!raw || t.startsWith("optimizations") || t.startsWith("model:")) return false;
          if (/^[-•*]/.test(raw) || /^\d+[.)]/.test(raw)) return false;
          return true;
        })
        .join("\n")
        .trim();
      if (planBody) chunks.push(planBody);
      if (opts.length) {
        chunks.push("Optimizations:\n" + opts.map((o) => `- ${o}`).join("\n"));
      }
      if (generation.export_ready) chunks.push("Validation: layout accepted · export ready.");
      return chunks.join("\n\n");
    }
    if (analysis?.messages?.length) {
      const failed = (analysis.agent_trace || []).some((t) => t.status === "error");
      chunks.push(failed ? "Analyze finished with step failures." : "Analyze succeeded.");
      chunks.push(analysis.messages.join("\n"));
    }
    return chunks.join("\n\n") || "Analyze / Generate results will appear here.";
  }, [analysis, generation, trace]);

  async function ensureAnalysis(force = false): Promise<AnalyzeResponse> {
    if (
      !force &&
      analysis?.file_id &&
      analysis.scene_graph &&
      (!fileKey || analyzedFileKey === fileKey)
    ) {
      return analysis;
    }
    if (!file || !fileKey) {
      throw new Error("Choose a floor-plan image first.");
    }
    if (!resolvedRequirements) {
      throw new Error("Requirements is required.");
    }
    const uploaded = await uploadImage(file);
    const result = await analyze(uploaded.file_id, true, resolvedRequirements);
    setAnalysis(result);
    setAnalyzedFileKey(fileKey);
    if (result.scene_graph) {
      const exp = await exportSvg(uploaded.file_id, result.scene_graph);
      setSvgUrl(downloadUrl(exp.download_url));
    }
    if (!result.file_id || !result.scene_graph) {
      throw new Error("Could not build a scene graph from the image.");
    }
    return result;
  }

  async function onAnalyze() {
    if (!file) {
      setError("Choose a floor-plan image first.");
      return;
    }
    if (!resolvedRequirements) {
      setError("Enter Requirements before Analyze.");
      return;
    }
    setBusy(true);
    setError(null);
    setGeneration(null);
    try {
      await ensureAnalysis(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Analyze failed");
    } finally {
      setBusy(false);
    }
  }

  async function onGenerate() {
    if (!resolvedRequirements) {
      setError("Enter Requirements before Generate.");
      return;
    }
    if (!resolvedPrompt) {
      setError("Enter a Design prompt to generate.");
      return;
    }
    if (!file && !(analysis?.file_id && analysis.scene_graph)) {
      setError("Choose a floor-plan image first.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const current = await ensureAnalysis();
      const result = await generate(
        current.file_id,
        resolvedPrompt,
        current.scene_graph,
        resolvedRequirements
      );
      setGeneration(result);
      if (result.updated_scene_graph) {
        setAnalysis((prev) => {
          const base = prev || current;
          return {
            ...base,
            scene_graph: result.updated_scene_graph,
            agent_trace: mergeAgentTraces(base.agent_trace || [], result.agent_trace || []),
          };
        });
        const exp = await exportSvg(current.file_id, result.updated_scene_graph);
        setSvgUrl(downloadUrl(exp.download_url));
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Generate failed");
    } finally {
      setBusy(false);
    }
  }

  function onReset() {
    setFile(null);
    setFileInputKey((k) => k + 1);
    setAnalyzedFileKey(null);
    setRequirements("");
    setDesignPrompt("Optimize this floor plan");
    setAnalysis(null);
    setGeneration(null);
    setSvgUrl(null);
    setImageUrl(null);
    setBusy(false);
    setError(null);
  }

  return (
    <main className="app-shell">
      <header className="hero">
        <h1 className="brand">
          Architectural <em>Design</em> Assistant
        </h1>
        <p className="lede">
          Upload a floor-plan image, fill required Requirements and Design prompt, then Generate.
        </p>
      </header>

      <div className="grid">
        <aside className="stack">
          <section className="panel">
            <h2>Upload</h2>
            <label>
              Floor plan image <span className="hint">required</span>
              <input
                key={fileInputKey}
                type="file"
                accept="image/*"
                onChange={(e) => setFile(e.target.files?.[0] || null)}
              />
            </label>
            <label>
              Requirements <span className="hint">required</span>
              <textarea
                translate="no"
                value={requirements}
                onChange={(e) => setRequirements(e.target.value)}
                placeholder="Thiết kế căn hộ 100m², 3 phòng ngủ, tối ưu ánh sáng tự nhiên."
                required
              />
            </label>
            <label>
              Design prompt <span className="hint">required</span>
              <textarea
                translate="no"
                value={designPrompt}
                onChange={(e) => setDesignPrompt(e.target.value)}
                placeholder="Optimize this floor plan"
                required
              />
            </label>
            <div className="btn-row">
              <button
                className="btn-action"
                onClick={onAnalyze}
                disabled={busy || !canAnalyze}
                title="Detect rooms and openings"
              >
                <span className="btn-label">{busy ? "Working…" : "Analyze"}</span>
                <span className="btn-hint">Detect</span>
              </button>
              <button
                className="btn-action secondary"
                onClick={onGenerate}
                disabled={busy || !canGenerate}
                title="Design from prompt + image"
              >
                <span className="btn-label">Generate</span>
                <span className="btn-hint">Design</span>
              </button>
              <button
                className="btn-action secondary"
                onClick={onReset}
                disabled={busy}
                title="Clear all inputs"
              >
                <span className="btn-label">Reset</span>
                <span className="btn-hint">Clear</span>
              </button>
            </div>
            {!canGenerate && !busy && (
              <p className="field-guide">
                {!file && !analysis?.scene_graph
                  ? "Generate needs an image + Requirements + Design prompt."
                  : !resolvedRequirements
                    ? "Requirements is required."
                    : !resolvedPrompt
                      ? "Generate needs a Design prompt."
                      : null}
              </p>
            )}
            {error && <p className="error">{error}</p>}
          </section>

          <section className="panel">
            <h2>Agent workflow</h2>
            <AgentStatus trace={trace} />
          </section>

          <section className="panel">
            <h2>Detections</h2>
            <div className="det-grid det-grid-wide">
              <div className="metric">
                <strong>{counts.rooms}</strong>
                <span>Rooms</span>
              </div>
              <div className="metric">
                <strong>{counts.walls}</strong>
                <span>Walls</span>
              </div>
              <div className="metric">
                <strong>{counts.doors}</strong>
                <span>Doors</span>
              </div>
              <div className="metric">
                <strong>{counts.windows}</strong>
                <span>Windows</span>
              </div>
              {amenityMetrics.map((m) => (
                <div className="metric" key={m.key}>
                  <strong>{m.value}</strong>
                  <span>{m.label}</span>
                </div>
              ))}
            </div>
          </section>
        </aside>

        <section className="stack">
          <div className="panel">
            <h2>SVG preview</h2>
            <div className="preview">
              <SvgPreview url={svgUrl} />
            </div>
          </div>

          <div className="panel">
            <h2>Scene graph</h2>
            <SceneGraphView graph={graph} />
          </div>

          <div className="panel">
            <h2>3D preview</h2>
            <ThreePreview graph={graph} imageUrl={imageUrl} />
          </div>

          <div className="panel">
            <h2>Status</h2>
            <pre className="plan">{statusText}</pre>
          </div>
        </section>
      </div>
    </main>
  );
}
