"use client";

import { useMemo, useState } from "react";
import { AgentStatus } from "@/components/AgentStatus";
import { SceneGraphView } from "@/components/SceneGraphView";
import { SvgPreview } from "@/components/SvgPreview";
import { ThreePreview } from "@/components/ThreePreview";
import {
  analyze,
  downloadUrl,
  exportSvg,
  uploadImage,
  type AnalyzeResponse,
  type SceneGraph,
} from "@/lib/api";

export default function HomePage() {
  const [file, setFile] = useState<File | null>(null);
  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null);
  const [svgUrl, setSvgUrl] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const graph: SceneGraph | null = useMemo(
    () => analysis?.scene_graph || null,
    [analysis]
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

  const trace = analysis?.agent_trace || [];

  async function onAnalyze() {
    if (!file) {
      setError("Choose a floor-plan image first.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const uploaded = await uploadImage(file);
      const result = await analyze(uploaded.file_id, true);
      setAnalysis(result);
      if (result.scene_graph) {
        const exp = await exportSvg(uploaded.file_id, result.scene_graph);
        setSvgUrl(downloadUrl(exp.download_url));
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Analyze failed");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="app-shell">
      <header className="hero">
        <h1 className="brand">
          Architectural <em>Design</em> Assistant
        </h1>
        <p className="lede">
          Upload a floor-plan image to detect rooms and openings. Cars, pools, and furniture appear
          only when found in the image.
        </p>
      </header>

      <div className="grid">
        <aside className="stack">
          <section className="panel">
            <h2>Upload</h2>
            <label>
              Floor plan image
              <input
                type="file"
                accept="image/*"
                onChange={(e) => setFile(e.target.files?.[0] || null)}
              />
            </label>
            <div className="btn-row">
              <button onClick={onAnalyze} disabled={busy || !file}>
                {busy ? "Working…" : "Analyze"}
              </button>
            </div>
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
            <ThreePreview graph={graph} />
          </div>

          <div className="panel">
            <h2>Status</h2>
            <pre className="plan">
              {analysis?.messages.join("\n") || "Upload an image and click Analyze."}
            </pre>
          </div>
        </section>
      </div>
    </main>
  );
}
