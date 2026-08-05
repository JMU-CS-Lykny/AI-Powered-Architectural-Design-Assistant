"use client";

import { useEffect, useMemo, useRef } from "react";
import type { SceneGraph } from "@/lib/api";
import { placePropsInScene } from "@/lib/sceneProps";

type Props = {
  graph: SceneGraph | null;
  imageUrl?: string | null;
};

type BBox = { x1: number; y1: number; x2: number; y2: number };

const ROOM_PALETTE = [
  0xb8d4e8, 0xc5e1a5, 0xffe082, 0xf8bbd0, 0xb39ddb, 0x80cbc4, 0xffab91, 0x90caf9,
];

function roomColor(label: string, index: number): number {
  const l = label.toLowerCase();
  if (l.includes("bed")) return 0xa5d6a7;
  if (l.includes("living") || l.includes("lounge")) return 0x90caf9;
  if (l.includes("kitchen")) return 0xffe082;
  if (l.includes("bath") || l.includes("toilet") || l.includes("wash")) return 0xb3e5fc;
  if (l.includes("dining")) return 0xffcc80;
  if (l.includes("park") || l.includes("garage")) return 0xb0bec5;
  if (l.includes("garden") || l.includes("balcony")) return 0xc5e1a5;
  return ROOM_PALETTE[index % ROOM_PALETTE.length];
}

function isThinWall(bbox: BBox): boolean {
  const w = Math.abs(bbox.x2 - bbox.x1);
  const h = Math.abs(bbox.y2 - bbox.y1);
  const thin = Math.min(w, h);
  const long = Math.max(w, h);
  return thin > 0 && thin <= 28 && long >= thin * 3;
}

/**
 * Plan-locked 3D preview: floor texture uses full image pixel space (same as SVG),
 * high camera angle so it reads like the 2D plan.
 */
export function ThreePreview({ graph, imageUrl }: Props) {
  const mountRef = useRef<HTMLDivElement>(null);

  const counts = useMemo(() => {
    const nodes = graph?.nodes || [];
    return {
      rooms: nodes.filter((n) => n.type === "room").length,
      doors: nodes.filter((n) => n.type === "door").length,
      windows: nodes.filter((n) => n.type === "window").length,
      cars: nodes.filter((n) => n.type === "car").length,
      furniture: nodes.filter((n) => n.type === "furniture").length,
    };
  }, [graph]);

  const graphKey = useMemo(() => {
    if (!graph?.nodes?.length) return "";
    return `${graph.file_id}:${graph.nodes.length}:${imageUrl || ""}`;
  }, [graph, imageUrl]);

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
    const planUrl = imageUrl || null;

    async function boot() {
      const THREE = await import("three");
      const { OrbitControls } = await import("three/examples/jsm/controls/OrbitControls.js");
      if (disposed || !mount || !graphData?.nodes?.length) return;

      const width = mount.clientWidth || 640;
      const height = mount.clientHeight || 420;

      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0xeceff1);

      const camera = new THREE.PerspectiveCamera(35, width / height, 0.1, 20000);
      renderer = new THREE.WebGLRenderer({ antialias: true });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      renderer.setSize(width, height);
      mount.innerHTML = "";
      mount.appendChild(renderer.domElement);

      scene.add(new THREE.AmbientLight(0xffffff, 0.95));
      const key = new THREE.DirectionalLight(0xffffff, 0.55);
      key.position.set(120, 400, 80);
      scene.add(key);

      const group = new THREE.Group();
      const rooms = graphData.nodes.filter((n) => n.type === "room" && n.geometry?.bbox);
      const doors = graphData.nodes.filter((n) => n.type === "door" && n.geometry?.bbox);
      const windows = graphData.nodes.filter((n) => n.type === "window" && n.geometry?.bbox);
      const walls = graphData.nodes.filter((n) => {
        if (n.type !== "wall" || !n.geometry?.bbox) return false;
        return isThinWall(n.geometry.bbox as BBox);
      });

      // Prefer full image pixel frame when texture loads (matches SVG underlay)
      let worldW = 800;
      let worldH = 600;
      let planReady = false;

      if (planUrl) {
        const loader = new THREE.TextureLoader();
        loader.setCrossOrigin("anonymous");
        try {
          const texture = await new Promise<import("three").Texture>((resolve, reject) => {
            loader.load(planUrl, resolve, undefined, reject);
          });
          if (disposed) return;
          const img = texture.image as { width?: number; height?: number };
          worldW = Math.max(img?.width || 800, 100);
          worldH = Math.max(img?.height || 600, 100);
          texture.colorSpace = THREE.SRGBColorSpace;
          texture.anisotropy = renderer.capabilities.getMaxAnisotropy();
          const plan = new THREE.Mesh(
            new THREE.PlaneGeometry(worldW, worldH),
            new THREE.MeshStandardMaterial({ map: texture, roughness: 1, metalness: 0 })
          );
          plan.rotation.x = -Math.PI / 2;
          plan.position.y = 0;
          plan.receiveShadow = true;
          group.add(plan);
          planReady = true;
        } catch {
          planReady = false;
        }
      }

      if (!planReady) {
        let minX = Infinity;
        let minY = Infinity;
        let maxX = -Infinity;
        let maxY = -Infinity;
        for (const node of rooms) {
          const b = node.geometry.bbox as BBox;
          minX = Math.min(minX, b.x1);
          minY = Math.min(minY, b.y1);
          maxX = Math.max(maxX, b.x2);
          maxY = Math.max(maxY, b.y2);
        }
        if (!Number.isFinite(minX)) {
          minX = 0;
          minY = 0;
          maxX = 800;
          maxY = 600;
        }
        worldW = Math.max(maxX - minX, 100);
        worldH = Math.max(maxY - minY, 100);
        const slab = new THREE.Mesh(
          new THREE.PlaneGeometry(worldW, worldH),
          new THREE.MeshStandardMaterial({ color: 0xf5f5f5, roughness: 1 })
        );
        slab.rotation.x = -Math.PI / 2;
        group.add(slab);
      }

      // Origin at image center — same pixel space as SVG
      const cx = worldW / 2;
      const cy = worldH / 2;
      const span = Math.max(worldW, worldH);
      const wallH = Math.max(14, span * 0.035);

      const lawn = new THREE.Mesh(
        new THREE.CircleGeometry(span * 0.72, 64),
        new THREE.MeshStandardMaterial({ color: 0xa5d6a7, roughness: 1 })
      );
      lawn.rotation.x = -Math.PI / 2;
      lawn.position.y = -0.6;
      group.add(lawn);

      // Very light room tints (plan remains readable)
      rooms.forEach((node, index) => {
        const bbox = node.geometry.bbox as BBox;
        const w = Math.max(bbox.x2 - bbox.x1, 4);
        const d = Math.max(bbox.y2 - bbox.y1, 4);
        const px = (bbox.x1 + bbox.x2) / 2 - cx;
        const pz = (bbox.y1 + bbox.y2) / 2 - cy;
        const plate = new THREE.Mesh(
          new THREE.BoxGeometry(w * 0.98, 0.35, d * 0.98),
          new THREE.MeshStandardMaterial({
            color: roomColor(node.label || "", index),
            transparent: true,
            opacity: planReady ? 0.18 : 0.75,
            roughness: 0.95,
            depthWrite: false,
          })
        );
        plate.position.set(px, 0.25, pz);
        group.add(plate);
      });

      // Thin detected walls only (skip fat blobs that become black bars)
      const wallMat = new THREE.MeshStandardMaterial({ color: 0x263238, roughness: 0.7 });
      for (const node of walls.slice(0, 40)) {
        const bbox = node.geometry.bbox as BBox;
        const w = Math.max(bbox.x2 - bbox.x1, 1);
        const d = Math.max(bbox.y2 - bbox.y1, 1);
        const mesh = new THREE.Mesh(
          new THREE.BoxGeometry(w, wallH, d),
          wallMat
        );
        mesh.position.set(
          (bbox.x1 + bbox.x2) / 2 - cx,
          wallH / 2,
          (bbox.y1 + bbox.y2) / 2 - cy
        );
        group.add(mesh);
      }

      // Slim openings
      for (const node of doors) {
        const bbox = node.geometry.bbox as BBox;
        const w = Math.max(bbox.x2 - bbox.x1, 3);
        const d = Math.max(bbox.y2 - bbox.y1, 2);
        const door = new THREE.Mesh(
          new THREE.BoxGeometry(w, wallH * 0.7, Math.min(d, 4)),
          new THREE.MeshStandardMaterial({ color: 0xe53935, roughness: 0.45 })
        );
        door.position.set(
          (bbox.x1 + bbox.x2) / 2 - cx,
          wallH * 0.35,
          (bbox.y1 + bbox.y2) / 2 - cy
        );
        group.add(door);
      }
      for (const node of windows) {
        const bbox = node.geometry.bbox as BBox;
        const w = Math.max(bbox.x2 - bbox.x1, 4);
        const d = Math.max(bbox.y2 - bbox.y1, 2);
        const win = new THREE.Mesh(
          new THREE.BoxGeometry(w, wallH * 0.35, Math.min(d, 3)),
          new THREE.MeshStandardMaterial({
            color: 0x29b6f6,
            transparent: true,
            opacity: 0.65,
          })
        );
        win.position.set(
          (bbox.x1 + bbox.x2) / 2 - cx,
          wallH * 0.5,
          (bbox.y1 + bbox.y2) / 2 - cy
        );
        group.add(win);
      }

      // Amenities only (no oversized clutter)
      placePropsInScene(THREE, group, graphData.nodes, { cx, cy });
      scene.add(group);

      // High “plan view” camera — reads like SVG
      camera.position.set(span * 0.08, span * 0.95, span * 0.55);
      camera.lookAt(0, 0, 0);

      controls = new OrbitControls(camera, renderer.domElement);
      controls.enableDamping = true;
      controls.target.set(0, 0, 0);
      controls.maxPolarAngle = Math.PI * 0.42;
      controls.minDistance = span * 0.45;
      controls.maxDistance = span * 2.2;

      const onResize = () => {
        if (!mount || !renderer) return;
        const w = mount.clientWidth || 640;
        const h = mount.clientHeight || 420;
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      };
      window.addEventListener("resize", onResize);

      const animate = () => {
        if (disposed) return;
        frame = requestAnimationFrame(animate);
        controls?.update();
        renderer?.render(scene, camera);
      };
      animate();

      return () => window.removeEventListener("resize", onResize);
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
  }, [graph, graphKey, imageUrl]);

  if (!graph?.nodes?.length) {
    return (
      <div className="three-placeholder">
        <div>
          <strong>3D Preview</strong>
          <div>Run Analyze / Generate — plan texture appears after upload</div>
        </div>
      </div>
    );
  }

  const legend = [
    { key: "rooms", label: `Rooms (${counts.rooms})`, className: "room" },
    counts.doors > 0 ? { key: "doors", label: `Doors (${counts.doors})`, className: "door" } : null,
    counts.windows > 0
      ? { key: "windows", label: `Windows (${counts.windows})`, className: "window" }
      : null,
    counts.cars > 0 ? { key: "car", label: `Cars (${counts.cars})`, className: "car" } : null,
    counts.furniture > 0
      ? { key: "furniture", label: `Furniture (${counts.furniture})`, className: "furniture" }
      : null,
  ].filter(Boolean) as Array<{ key: string; label: string; className: string }>;

  return (
    <div className="three-wrap">
      <div className="three-canvas" ref={mountRef} />
      <p className="three-hint">
        Plan-locked view (same image as SVG) · Drag to orbit · Scroll to zoom
        {!imageUrl ? " · Upload/analyze again to load floor-plan texture" : ""}
      </p>
      <ul className="three-legend">
        {legend.map((item) => (
          <li key={item.key}>
            <span className={`swatch ${item.className}`} /> {item.label}
          </li>
        ))}
      </ul>
    </div>
  );
}
