import type * as THREE from "three";
import type { SceneGraph } from "@/lib/api";

type BBox = { x1: number; y1: number; x2: number; y2: number };

function bboxOf(node: SceneGraph["nodes"][number]): BBox | null {
  const bbox = node.geometry?.bbox as BBox | undefined;
  if (!bbox || bbox.x2 <= bbox.x1 || bbox.y2 <= bbox.y1) return null;
  return bbox;
}

/** Build a simple sedan from boxes/cylinders. */
export function createCar(
  THREE: typeof import("three"),
  scale = 1,
  color = 0xc45c26
): THREE.Group {
  const car = new THREE.Group();
  car.name = "car";

  const bodyMat = new THREE.MeshStandardMaterial({
    color,
    roughness: 0.35,
    metalness: 0.45,
  });
  const glassMat = new THREE.MeshStandardMaterial({
    color: 0x87ceeb,
    transparent: true,
    opacity: 0.65,
    roughness: 0.1,
    metalness: 0.2,
  });
  const tireMat = new THREE.MeshStandardMaterial({ color: 0x1a1a1a, roughness: 0.9 });
  const rimMat = new THREE.MeshStandardMaterial({ color: 0xd0d0d0, metalness: 0.8, roughness: 0.3 });

  const body = new THREE.Mesh(new THREE.BoxGeometry(18 * scale, 4.2 * scale, 8 * scale), bodyMat);
  body.position.y = 3.2 * scale;
  car.add(body);

  const cabin = new THREE.Mesh(new THREE.BoxGeometry(9 * scale, 3.2 * scale, 7.2 * scale), bodyMat);
  cabin.position.set(-1 * scale, 6.2 * scale, 0);
  car.add(cabin);

  const windshield = new THREE.Mesh(new THREE.BoxGeometry(0.4 * scale, 2.6 * scale, 6.4 * scale), glassMat);
  windshield.position.set(3.4 * scale, 6.1 * scale, 0);
  windshield.rotation.z = -0.35;
  car.add(windshield);

  const rearGlass = windshield.clone();
  rearGlass.position.set(-5.2 * scale, 6.1 * scale, 0);
  rearGlass.rotation.z = 0.35;
  car.add(rearGlass);

  const wheelGeo = new THREE.CylinderGeometry(1.8 * scale, 1.8 * scale, 1.2 * scale, 16);
  const rimGeo = new THREE.CylinderGeometry(1.0 * scale, 1.0 * scale, 1.25 * scale, 12);
  const wheelPositions: Array<[number, number, number]> = [
    [5.5 * scale, 1.8 * scale, 4.2 * scale],
    [5.5 * scale, 1.8 * scale, -4.2 * scale],
    [-5.5 * scale, 1.8 * scale, 4.2 * scale],
    [-5.5 * scale, 1.8 * scale, -4.2 * scale],
  ];
  for (const [x, y, z] of wheelPositions) {
    const tire = new THREE.Mesh(wheelGeo, tireMat);
    tire.rotation.z = Math.PI / 2;
    tire.position.set(x, y, z);
    car.add(tire);
    const rim = new THREE.Mesh(rimGeo, rimMat);
    rim.rotation.z = Math.PI / 2;
    rim.position.set(x, y, z);
    car.add(rim);
  }

  return car;
}

/** Rectangular pool with water surface and deck border. */
export function createSwimmingPool(
  THREE: typeof import("three"),
  width = 40,
  depth = 22
): THREE.Group {
  const pool = new THREE.Group();
  pool.name = "swimming_pool";

  const deck = new THREE.Mesh(
    new THREE.BoxGeometry(width + 8, 1.2, depth + 8),
    new THREE.MeshStandardMaterial({ color: 0xe8e0d4, roughness: 0.85 })
  );
  deck.position.y = 0.4;
  pool.add(deck);

  const basin = new THREE.Mesh(
    new THREE.BoxGeometry(width, 3.5, depth),
    new THREE.MeshStandardMaterial({ color: 0xb8c4c8, roughness: 0.6 })
  );
  basin.position.y = 0.2;
  pool.add(basin);

  const water = new THREE.Mesh(
    new THREE.BoxGeometry(width - 2, 0.6, depth - 2),
    new THREE.MeshStandardMaterial({
      color: 0x2a9fd8,
      transparent: true,
      opacity: 0.72,
      roughness: 0.15,
      metalness: 0.25,
    })
  );
  water.position.y = 2.2;
  water.name = "pool_water";
  pool.add(water);

  const railMat = new THREE.MeshStandardMaterial({ color: 0xd0d5d8, metalness: 0.7, roughness: 0.3 });
  for (const z of [-depth * 0.35, depth * 0.35]) {
    const rail = new THREE.Mesh(new THREE.CylinderGeometry(0.25, 0.25, 5, 8), railMat);
    rail.position.set(-width * 0.45, 3.5, z);
    pool.add(rail);
  }

  return pool;
}

function makeBox(
  THREE: typeof import("three"),
  w: number,
  h: number,
  d: number,
  color: number,
  opts?: { roughness?: number; metalness?: number }
): THREE.Mesh {
  return new THREE.Mesh(
    new THREE.BoxGeometry(w, h, d),
    new THREE.MeshStandardMaterial({
      color,
      roughness: opts?.roughness ?? 0.7,
      metalness: opts?.metalness ?? 0.05,
    })
  );
}

export function createLivingFurniture(THREE: typeof import("three"), scale = 1): THREE.Group {
  const g = new THREE.Group();
  g.name = "furniture_living";
  const sofa = makeBox(THREE, 16 * scale, 4 * scale, 6 * scale, 0x3d4f5f);
  sofa.position.set(0, 2 * scale, 0);
  g.add(sofa);
  const back = makeBox(THREE, 16 * scale, 5 * scale, 1.4 * scale, 0x2f3e4c);
  back.position.set(0, 4.5 * scale, -2.4 * scale);
  g.add(back);
  for (const x of [-7 * scale, 7 * scale]) {
    const arm = makeBox(THREE, 1.5 * scale, 3.2 * scale, 6 * scale, 0x354655);
    arm.position.set(x, 3.2 * scale, 0);
    g.add(arm);
  }
  const table = makeBox(THREE, 8 * scale, 1.2 * scale, 4 * scale, 0x8b6914, { roughness: 0.5 });
  table.position.set(0, 1.2 * scale, 8 * scale);
  g.add(table);
  return g;
}

export function createBedroomFurniture(THREE: typeof import("three"), scale = 1): THREE.Group {
  const g = new THREE.Group();
  g.name = "furniture_bedroom";
  const frame = makeBox(THREE, 14 * scale, 2.2 * scale, 18 * scale, 0x6b4f3a);
  frame.position.set(0, 1.5 * scale, 0);
  g.add(frame);
  const mattress = makeBox(THREE, 13.2 * scale, 1.6 * scale, 17 * scale, 0xf2efe8);
  mattress.position.set(0, 3.2 * scale, 0);
  g.add(mattress);
  const head = makeBox(THREE, 14 * scale, 6 * scale, 1.2 * scale, 0x5a4030);
  head.position.set(0, 4.5 * scale, -8.5 * scale);
  g.add(head);
  return g;
}

export function createGenericFurniture(THREE: typeof import("three"), scale = 1): THREE.Group {
  const g = new THREE.Group();
  g.name = "furniture_generic";
  const table = makeBox(THREE, 8 * scale, 3.5 * scale, 8 * scale, 0x8b6914);
  table.position.y = 2 * scale;
  g.add(table);
  return g;
}

function furnitureForLabel(THREE: typeof import("three"), label: string, scale: number): THREE.Group {
  const l = label.toLowerCase();
  // Whole-word only — avoid treating room label "Bedroom" as a bed
  if (/\b(bed|beds|mattress)\b/.test(l) && !/\bbedroom\b/.test(l)) {
    return createBedroomFurniture(THREE, scale);
  }
  if (/\b(sofa|couch|lounge)\b/.test(l)) return createLivingFurniture(THREE, scale);
  return createGenericFurniture(THREE, scale);
}

/**
 * Place cars / pools / furniture ONLY at detected scene-graph node bboxes.
 * No default off-layout positions.
 */
export function placePropsInScene(
  THREE: typeof import("three"),
  group: THREE.Group,
  nodes: SceneGraph["nodes"],
  origin: { cx: number; cy: number }
): void {
  for (const node of nodes) {
    const bbox = bboxOf(node);
    if (!bbox) continue;

    const w = Math.max(bbox.x2 - bbox.x1, 4);
    const d = Math.max(bbox.y2 - bbox.y1, 4);
    const px = (bbox.x1 + bbox.x2) / 2 - origin.cx;
    const pz = (bbox.y1 + bbox.y2) / 2 - origin.cy;
    const yaw = w >= d ? 0 : Math.PI / 2;

    if (node.type === "car") {
      const scale = Math.max(w, d) / 22;
      const car = createCar(THREE, Math.max(0.35, Math.min(scale, 2.2)));
      car.position.set(px, 0, pz);
      car.rotation.y = yaw;
      group.add(car);
      continue;
    }

    if (node.type === "pool") {
      const pool = createSwimmingPool(THREE, Math.max(w, 12), Math.max(d, 8));
      pool.position.set(px, 0, pz);
      group.add(pool);
      continue;
    }

    if (node.type === "furniture") {
      const scale = Math.min(w, d) / 22;
      const furniture = furnitureForLabel(
        THREE,
        node.label || "",
        Math.max(0.35, Math.min(scale, 1.6))
      );
      furniture.position.set(px, 0.15, pz);
      furniture.rotation.y = yaw;
      group.add(furniture);
    }
  }
}
