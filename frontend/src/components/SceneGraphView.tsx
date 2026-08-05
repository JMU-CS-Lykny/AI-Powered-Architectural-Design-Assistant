"use client";

import { useMemo } from "react";
import {
  Background,
  Controls,
  MiniMap,
  ReactFlow,
  type Edge,
  type Node,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import type { SceneGraph } from "@/lib/api";

const TYPE_COLOR: Record<string, string> = {
  room: "#D6EAF8",
  door: "#F5B7B1",
  window: "#AED6F1",
  wall: "#D5D8DC",
  car: "#E8A87C",
  pool: "#7EC8E3",
  furniture: "#A8B5C0",
};

type Props = { graph: SceneGraph | null };

export function SceneGraphView({ graph }: Props) {
  const { nodes, edges } = useMemo(() => {
    if (!graph) return { nodes: [] as Node[], edges: [] as Edge[] };

    const nodes: Node[] = graph.nodes.map((n, i) => {
      const bbox = (n.geometry?.bbox || {}) as {
        x1?: number;
        y1?: number;
      };
      return {
        id: n.id,
        position: {
          x: (bbox.x1 ?? (i % 4) * 160) * 0.6,
          y: (bbox.y1 ?? Math.floor(i / 4) * 100) * 0.6,
        },
        data: { label: `${n.label} (${n.type})` },
        style: {
          background: TYPE_COLOR[n.type] || "#eee",
          border: "1px solid #1c1917",
          borderRadius: 4,
          fontSize: 12,
          padding: 8,
          width: 140,
        },
      };
    });

    const edges: Edge[] = graph.edges.map((e, i) => ({
      id: `e-${i}`,
      source: e.source,
      target: e.target,
      label: e.relation,
      animated: e.relation === "connected",
      style: { stroke: "#3d4f5f" },
    }));

    return { nodes, edges };
  }, [graph]);

  if (!graph) {
    return <div className="preview">Scene graph will appear after analysis.</div>;
  }

  return (
    <div className="graph-wrap">
      <ReactFlow nodes={nodes} edges={edges} fitView>
        <Background gap={18} size={1} />
        <MiniMap />
        <Controls />
      </ReactFlow>
    </div>
  );
}