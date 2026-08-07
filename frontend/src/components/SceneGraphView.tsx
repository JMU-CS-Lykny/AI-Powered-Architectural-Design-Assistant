"use client";

import { useEffect, useMemo, useRef } from "react";
import {
  Background,
  Controls,
  ReactFlow,
  ReactFlowProvider,
  useReactFlow,
  type Edge,
  type Node,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import type { SceneGraph } from "@/lib/api";

const TYPE_COLOR: Record<string, string> = {
  room: "#D6EAF8",
  door: "#F5B7B1",
  window: "#AED6F1",
  car: "#E8A87C",
  furniture: "#A8B5C0",
};

type Props = { graph: SceneGraph | null };
type BBox = { x1: number; y1: number; x2: number; y2: number };

function nodeBBox(node: SceneGraph["nodes"][number]): BBox | null {
  const bbox = (node.geometry?.bbox || {}) as Partial<BBox>;
  if (
    typeof bbox.x1 === "number" &&
    typeof bbox.y1 === "number" &&
    typeof bbox.x2 === "number" &&
    typeof bbox.y2 === "number" &&
    bbox.x2 > bbox.x1 &&
    bbox.y2 > bbox.y1
  ) {
    return { x1: bbox.x1, y1: bbox.y1, x2: bbox.x2, y2: bbox.y2 };
  }
  return null;
}

function humanLabel(label: string): string {
  const t = (label || "").trim();
  if (!t) return "Room";
  if (/^room[_-]/i.test(t)) {
    const rest = t.replace(/^room[_-]*/i, "").replace(/[_-]+/g, " ");
    return rest.length > 2 ? rest : "Room";
  }
  return t.length > 20 ? `${t.slice(0, 18)}…` : t;
}

function roomFill(label: string): string {
  const l = label.toLowerCase();
  if (l.includes("bed")) return "#C8E6C9";
  if (l.includes("kitchen")) return "#FFE0B2";
  if (l.includes("living") || l.includes("lounge")) return "#BBDEFB";
  if (l.includes("dining")) return "#FFECB3";
  if (l.includes("toilet") || l.includes("bath") || l.includes("wash")) return "#B2EBF2";
  if (l.includes("park") || l.includes("garage")) return "#CFD8DC";
  if (l.includes("garden") || l.includes("balcony")) return "#DCEDC8";
  if (l.includes("utility")) return "#E1BEE7";
  return "#D6EAF8";
}

/** Canvas minimap that mirrors the floor-plan spatial layout (not React Flow's node soup). */
function SceneFloorMap({
  rooms,
}: {
  rooms: Array<{ id: string; label: string; bbox: BBox }>;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !rooms.length) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = canvas.clientWidth || 220;
    const cssH = canvas.clientHeight || 160;
    canvas.width = Math.floor(cssW * dpr);
    canvas.height = Math.floor(cssH * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const pad = 10;
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const r of rooms) {
      minX = Math.min(minX, r.bbox.x1);
      minY = Math.min(minY, r.bbox.y1);
      maxX = Math.max(maxX, r.bbox.x2);
      maxY = Math.max(maxY, r.bbox.y2);
    }
    const spanX = Math.max(maxX - minX, 1);
    const spanY = Math.max(maxY - minY, 1);
    const scale = Math.min((cssW - pad * 2) / spanX, (cssH - pad * 2) / spanY);

    ctx.clearRect(0, 0, cssW, cssH);
    ctx.fillStyle = "#F7F5F1";
    ctx.fillRect(0, 0, cssW, cssH);
    ctx.strokeStyle = "#E7E5E4";
    ctx.strokeRect(0.5, 0.5, cssW - 1, cssH - 1);

    for (const r of rooms) {
      const x = pad + (r.bbox.x1 - minX) * scale;
      const y = pad + (r.bbox.y1 - minY) * scale;
      const w = Math.max((r.bbox.x2 - r.bbox.x1) * scale, 2);
      const h = Math.max((r.bbox.y2 - r.bbox.y1) * scale, 2);
      ctx.fillStyle = roomFill(r.label);
      ctx.strokeStyle = "#1C1917";
      ctx.lineWidth = 1;
      ctx.globalAlpha = 0.9;
      ctx.fillRect(x, y, w, h);
      ctx.globalAlpha = 1;
      ctx.strokeRect(x, y, w, h);
      if (w > 28 && h > 14) {
        ctx.fillStyle = "#1C1917";
        ctx.font = "600 8px DM Sans, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        const label = humanLabel(r.label);
        ctx.fillText(label.slice(0, 12), x + w / 2, y + h / 2, w - 4);
      }
    }
  }, [rooms]);

  if (!rooms.length) {
    return <div className="scene-floor-map empty">No room geometry</div>;
  }

  return (
    <div className="scene-floor-map">
      <div className="scene-floor-map-title">Scene map</div>
      <canvas ref={canvasRef} className="scene-floor-map-canvas" />
    </div>
  );
}

function FitViewOnChange({ revision }: { revision: string }) {
  const { fitView } = useReactFlow();
  useEffect(() => {
    const id = window.setTimeout(() => {
      void fitView({ padding: 0.2, duration: 200 });
    }, 50);
    return () => window.clearTimeout(id);
  }, [revision, fitView]);
  return null;
}

function SceneGraphCanvas({ graph }: { graph: SceneGraph }) {
  const { rooms, flowNodes, flowEdges, revision } = useMemo(() => {
    const roomNodes = graph.nodes.filter((n) => n.type === "room" && nodeBBox(n));
    const openings = graph.nodes.filter(
      (n) =>
        (n.type === "door" || n.type === "window" || n.type === "car" || n.type === "furniture") &&
        nodeBBox(n)
    );

    const roomSpatial = roomNodes.map((n) => ({
      id: n.id,
      label: String(n.label || n.id),
      bbox: nodeBBox(n)!,
    }));

    // Compact chips at centroids (avoid giant overlapping bbox cards)
    const CHIP_W = 108;
    const CHIP_H = 36;
    const xs = roomSpatial.map((r) => (r.bbox.x1 + r.bbox.x2) / 2);
    const ys = roomSpatial.map((r) => (r.bbox.y1 + r.bbox.y2) / 2);
    const minX = Math.min(...xs, 0);
    const maxX = Math.max(...xs, 1);
    const minY = Math.min(...ys, 0);
    const maxY = Math.max(...ys, 1);
    const spanX = Math.max(maxX - minX, 1);
    const spanY = Math.max(maxY - minY, 1);
    const scale = Math.min(820 / spanX, 460 / spanY);

    type Pos = { id: string; x: number; y: number; label: string; type: string };
    const positions: Pos[] = roomSpatial.map((r) => ({
      id: r.id,
      x: ((r.bbox.x1 + r.bbox.x2) / 2 - minX) * scale - CHIP_W / 2,
      y: ((r.bbox.y1 + r.bbox.y2) / 2 - minY) * scale - CHIP_H / 2,
      label: humanLabel(r.label),
      type: "room",
    }));

    // Simple collision separation so chips don't stack
    for (let iter = 0; iter < 18; iter++) {
      for (let i = 0; i < positions.length; i++) {
        for (let j = i + 1; j < positions.length; j++) {
          const a = positions[i];
          const b = positions[j];
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const overlapX = CHIP_W + 8 - Math.abs(dx);
          const overlapY = CHIP_H + 8 - Math.abs(dy);
          if (overlapX > 0 && overlapY > 0) {
            const pushX = (Math.sign(dx) || 1) * (overlapX / 2);
            const pushY = (Math.sign(dy) || 1) * (overlapY / 2);
            a.x += pushX;
            a.y += pushY;
            b.x -= pushX;
            b.y -= pushY;
          }
        }
      }
    }

    // Openings as small chips near rooms (not stacked on same coords)
    openings.forEach((n, idx) => {
      const bbox = nodeBBox(n)!;
      let x = ((bbox.x1 + bbox.x2) / 2 - minX) * scale - 40;
      let y = ((bbox.y1 + bbox.y2) / 2 - minY) * scale - 14;
      // nudge stacked openings
      x += (idx % 5) * 10;
      y += Math.floor(idx / 5) * 8;
      positions.push({
        id: n.id,
        x,
        y,
        label: humanLabel(String(n.label || n.type)),
        type: n.type,
      });
    });

    const flowNodes: Node[] = positions.map((p) => ({
      id: p.id,
      position: { x: p.x, y: p.y },
      data: { label: p.label },
      style: {
        background: TYPE_COLOR[p.type] || TYPE_COLOR.room,
        border: "1px solid #1c1917",
        borderRadius: 4,
        fontSize: p.type === "room" ? 11 : 10,
        padding: "6px 8px",
        width: p.type === "room" ? CHIP_W : 88,
        height: p.type === "room" ? CHIP_H : 28,
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        textAlign: "center",
      },
    }));

    const nodeIds = new Set(flowNodes.map((n) => n.id));
    // Prefer room↔room adjacent and door connected; drop dense "contains" spam on minimap graph
    const flowEdges: Edge[] = graph.edges
      .filter((e) => nodeIds.has(e.source) && nodeIds.has(e.target))
      .filter((e) => e.relation === "adjacent" || e.relation === "connected")
      .slice(0, 80)
      .map((e, i) => ({
        id: `e-${i}-${e.source}-${e.target}`,
        source: e.source,
        target: e.target,
        animated: e.relation === "connected",
        style: {
          stroke: e.relation === "connected" ? "#c45c26" : "#64748b",
          strokeWidth: e.relation === "connected" ? 2 : 1,
        },
      }));

    return {
      rooms: roomSpatial,
      flowNodes,
      flowEdges,
      revision: `${graph.file_id}-${roomSpatial.length}-${flowEdges.length}`,
    };
  }, [graph]);

  return (
    <div className="graph-shell">
      <div className="graph-layout">
        <div className="graph-wrap">
          <ReactFlow
            nodes={flowNodes}
            edges={flowEdges}
            fitView
            minZoom={0.15}
            maxZoom={2.5}
            nodesDraggable
            proOptions={{ hideAttribution: true }}
          >
            <Background gap={18} size={1} />
            <Controls showInteractive={false} />
            <FitViewOnChange revision={revision} />
          </ReactFlow>
        </div>
        <SceneFloorMap rooms={rooms} />
      </div>
      <p className="graph-legend">
        Rooms + doors/windows/car/furniture · Scene map = spatial floor layout
      </p>
    </div>
  );
}

export function SceneGraphView({ graph }: Props) {
  if (!graph) {
    return <div className="preview">Scene graph will appear after analysis.</div>;
  }

  return (
    <ReactFlowProvider>
      <SceneGraphCanvas graph={graph} />
    </ReactFlowProvider>
  );
}
