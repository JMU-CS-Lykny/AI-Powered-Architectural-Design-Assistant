"use client";

import { useEffect, useRef } from "react";
import type { SceneGraph } from "@/lib/api";
import { placePropsInScene } from "@/lib/sceneProps";

type Props = {
  graph: SceneGraph | null;
};

const TYPE_COLORS: Record<string, number> = {
  room: 0xd6eaf8,
  wall: 0x2c3e50,
  door: 0xe74c3c,
  window: 0x3498db,
  car: 0xc45c26,
  pool: 0x2a9fd8,
  furniture: 0x3d4f5f,
};

const TYPE_HEIGHT: Record<string, number> = {
  room: 10,
  wall: 34,
  door: 30,
  window: 20,
  car: 0,
  pool: 0,
  furniture: 0,
};

/**
 * Extrude architectural nodes; place amenity props only at detected bboxes.
 */
export function ThreePreview({ graph }: Props) {
  const mountRef = useRef<HTMLDivElement>(null);

  const amenityCounts = {
    cars: graph?.nodes.filter((n) => n.type === "car").length ?? 0,
    pools: graph?.nodes.filter((n) => n.type === "pool").length ?? 0,
    furniture: graph?.nodes.filter((n) => n.type === "furniture").length ?? 0,
  };

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount || !graph?.nodes?.length) return;

    let disposed = false;
    let frame = 0;
    let renderer: import("three").WebGLRenderer | null = null;
    let controls: InstanceType<
      typeof import("three/examples/jsm/controls/OrbitControls.js").OrbitControls
    > | null = null;
    const graphData = graph;

    async function boot() {
      const THREE = await import("three");
      const { OrbitControls } = await import("three/examples/jsm/controls/OrbitControls.js");
      if (disposed || !mount || !graphData?.nodes?.length) return;

      const width = mount.clientWidth || 640;
      const height = mount.clientHeight || 280;

      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0xeef5f0);

      const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 5000);
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      renderer.setSize(width, height);
      mount.innerHTML = "";
      mount.appendChild(renderer.domElement);

      const ambient = new THREE.AmbientLight(0xffffff, 0.7);
      const key = new THREE.DirectionalLight(0xffffff, 0.95);
      key.position.set(140, 220, 100);
      const fill = new THREE.DirectionalLight(0xb8d4ff, 0.35);
      fill.position.set(-120, 80, -60);
      scene.add(ambient, key, fill);

      const group = new THREE.Group();
      const nodes = graphData.nodes.filter((n) => n.geometry?.bbox);

      let minX = Infinity;
      let minY = Infinity;
      let maxX = -Infinity;
      let maxY = -Infinity;

      for (const node of nodes) {
        const bbox = node.geometry.bbox as {
          x1: number;
          y1: number;
          x2: number;
          y2: number;
        };
        minX = Math.min(minX, bbox.x1);
        minY = Math.min(minY, bbox.y1);
        maxX = Math.max(maxX, bbox.x2);
        maxY = Math.max(maxY, bbox.y2);
      }

      if (!Number.isFinite(minX)) {
        minX = 0;
        minY = 0;
        maxX = 100;
        maxY = 100;
      }

      const cx = (minX + maxX) / 2;
      const cy = (minY + maxY) / 2;
      const span = Math.max(maxX - minX, maxY - minY, 80);

      const lawn = new THREE.Mesh(
        new THREE.CircleGeometry(span * 0.95, 48),
        new THREE.MeshStandardMaterial({ color: 0x8fbc8f, roughness: 1, metalness: 0 })
      );
      lawn.rotation.x = -Math.PI / 2;
      lawn.position.y = -0.6;
      group.add(lawn);

      for (const node of nodes) {
        // Amenity meshes are placed by placePropsInScene — skip box shells for them
        if (node.type === "car" || node.type === "pool" || node.type === "furniture") {
          continue;
        }
        const bbox = node.geometry.bbox as {
          x1: number;
          y1: number;
          x2: number;
          y2: number;
        };
        const w = Math.max(bbox.x2 - bbox.x1, 2);
        const d = Math.max(bbox.y2 - bbox.y1, 2);
        const h = TYPE_HEIGHT[node.type] ?? 16;
        const color = TYPE_COLORS[node.type] ?? 0xcccccc;
        const isRoom = node.type === "room";

        const geometry = new THREE.BoxGeometry(w, h, d);
        const material = new THREE.MeshStandardMaterial({
          color,
          transparent: isRoom,
          opacity: isRoom ? 0.28 : 0.92,
          roughness: 0.55,
          metalness: 0.05,
          depthWrite: !isRoom,
        });
        const mesh = new THREE.Mesh(geometry, material);
        mesh.position.set((bbox.x1 + bbox.x2) / 2 - cx, h / 2, (bbox.y1 + bbox.y2) / 2 - cy);
        group.add(mesh);

        if (isRoom) {
          const floor = new THREE.Mesh(
            new THREE.BoxGeometry(w * 0.98, 0.6, d * 0.98),
            new THREE.MeshStandardMaterial({ color: 0xf7f1e8, roughness: 0.9 })
          );
          floor.position.set(mesh.position.x, 0.3, mesh.position.z);
          group.add(floor);
        } else {
          const edges = new THREE.EdgesGeometry(geometry);
          const line = new THREE.LineSegments(
            edges,
            new THREE.LineBasicMaterial({ color: 0x1c1917, transparent: true, opacity: 0.3 })
          );
          line.position.copy(mesh.position);
          group.add(line);
        }
      }

      // Props ONLY at detected car / pool / furniture bboxes
      placePropsInScene(THREE, group, graphData.nodes, { cx, cy });

      const poolWater = group.getObjectByName("pool_water");
      scene.add(group);

      camera.position.set(span * 1.05, span * 0.7, span * 1.05);
      camera.lookAt(0, 4, 0);

      controls = new OrbitControls(camera, renderer.domElement);
      controls.enableDamping = true;
      controls.target.set(0, 6, 0);
      controls.maxPolarAngle = Math.PI * 0.49;

      const onResize = () => {
        if (!mount || !renderer) return;
        const w = mount.clientWidth || 640;
        const h = mount.clientHeight || 280;
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      };
      window.addEventListener("resize", onResize);

      const clock = new THREE.Clock();
      const animate = () => {
        if (disposed) return;
        frame = requestAnimationFrame(animate);
        const t = clock.getElapsedTime();
        if (poolWater) {
          poolWater.position.y = 2.2 + Math.sin(t * 1.6) * 0.12;
          const mat = (poolWater as import("three").Mesh)
            .material as import("three").MeshStandardMaterial;
          if (mat) mat.opacity = 0.68 + Math.sin(t * 2.1) * 0.06;
        }
        controls?.update();
        renderer?.render(scene, camera);
      };
      animate();

      return () => {
        window.removeEventListener("resize", onResize);
      };
    }

    let detachResize: (() => void) | undefined;
    void boot().then((cleanup) => {
      detachResize = cleanup;
    });

    return () => {
      disposed = true;
      cancelAnimationFrame(frame);
      detachResize?.();
      controls?.dispose();
      if (renderer) {
        renderer.dispose();
        renderer.domElement.remove();
      }
      if (mount) mount.innerHTML = "";
    };
  }, [graph]);

  if (!graph?.nodes?.length) {
    return (
      <div className="three-placeholder">
        <div>
          <strong>3D Preview</strong>
          <div>Run Analyze — props appear only where detected</div>
        </div>
      </div>
    );
  }

  const legend = [
    amenityCounts.cars > 0
      ? { key: "car", label: `Cars (${amenityCounts.cars})`, className: "car" }
      : null,
    amenityCounts.pools > 0
      ? { key: "pool", label: `Pools (${amenityCounts.pools})`, className: "pool" }
      : null,
    amenityCounts.furniture > 0
      ? {
          key: "furniture",
          label: `Furniture (${amenityCounts.furniture})`,
          className: "furniture",
        }
      : null,
  ].filter(Boolean) as Array<{ key: string; label: string; className: string }>;

  return (
    <div className="three-wrap">
      <div className="three-canvas" ref={mountRef} />
      {legend.length > 0 && (
        <ul className="three-legend">
          {legend.map((item) => (
            <li key={item.key}>
              <span className={`swatch ${item.className}`} /> {item.label}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
