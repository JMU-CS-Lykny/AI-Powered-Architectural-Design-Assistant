# AI-Powered Architectural Design Assistant

Turn a **floor-plan image** or **CAD (DXF)** file into a structured architectural scene graph, reason over it with **Graph Neural Networks** and **LLM agents**, validate geometry, and export **SVG / DXF** — with an interactive web UI for detection, scene graph, SVG, and 3D massing preview.

> Production-quality **research prototype** for AI Engineer interviews: clean architecture, replaceable models, modular pipelines, CUDA-ready Docker.

---

## What this application is

The Architectural Design Assistant is an end-to-end AI system for **computational floor-plan understanding and design assistance**.

You give it:

1. A **2D floor-plan image** (or DXF drawing)
2. Optional **natural-language requirements** (e.g. *“3 bedrooms, open kitchen, improve natural lighting”*)

It then:

1. Detects rooms, walls, doors, and windows (computer vision + OCR)
2. Builds a **scene graph** of spaces and openings
3. Runs a **GNN** over that graph
4. Uses an **LLM + multi-agent workflow** to propose layout improvements
5. Validates geometry (overlaps, areas, adjacency)
6. Exports **SVG** and **DXF**, and shows **2D SVG + 3D** previews in the UI

It is **not** a replacement for professional CAD/BIM tools. Detection is heuristic by default (OpenCV) so the full stack runs without multi‑GB model weights. Detectors, GNNs, and LLMs are designed to be **swapped** for production models later.

---

## Who it is for

| Audience | Why use it |
| --- | --- |
| AI / ML / CV engineers | Demo CV → graph → GNN → agents → geometry → export in one repo |
| Architecture / PropTech researchers | Prototype floor-plan parsing + LLM design reasoning |
| Interview / portfolio reviewers | Clean architecture, DI, Docker, tests, CUDA path |

---

## Core functions (what you can do)

### 1. Upload inputs

| Input | Formats | Purpose |
| --- | --- | --- |
| Floor-plan **image** | PNG, JPG/JPEG, WEBP, BMP, TIFF | Primary vision pipeline |
| CAD **DXF** | `.dxf` | Parse walls/doors/windows/rooms from layers |
| Design **requirements / prompts** | Free text | Guide LLM planner (e.g. add bedroom, improve lighting) |

### 2. Analyze (vision + graph + GNN)

- **Room detection** — closed regions / room polygons
- **Wall detection** — line segments (Hough-based heuristic)
- **Door detection** — arcs / openings
- **Window detection** — façade-like rectangles near borders
- **OCR** — room labels (mock by default; PaddleOCR optional)
- **Scene graph construction** — nodes + spatial edges
- **GNN inference** — GCN / GraphSAGE / GAT over the graph

### 3. Generate / optimize (LLM + agents)

Natural-language design intents, for example:

- *Optimize this floor plan*
- *Add another bedroom*
- *Improve natural lighting*
- *3 bedrooms, open kitchen*

**Agent workflow:**

```text
Vision → Graph → Planner → Geometry → Validation → Export
```

Agents: Vision, Graph, Planner, Geometry, Validation, Export (LangGraph when available; Python fallback otherwise).

### 4. Geometry validation

- Polygon validity / repair
- Overlap detection
- Area & bounding boxes
- Room adjacency
- Shortest path between rooms (adjacency graph)

### 5. Export & preview

| Output | Description |
| --- | --- |
| **SVG** | 2D floor-plan drawing for preview / download |
| **DXF** | CAD-friendly export (layers for rooms/walls/doors/windows) |
| **Scene graph UI** | Interactive React Flow graph |
| **3D preview** | Three.js rooms + **furniture**, **car**, and **swimming pool** props (orbit/drag) |

### 6. Web UI (Next.js)

Open **http://localhost:3000** after `docker compose up` (or local `npm run dev`):

1. Choose a floor-plan image
2. Enter requirements + design prompt
3. Click **Analyze** → detections, agents, SVG, scene graph, 3D
4. Click **Generate** → LLM plan / optimizations on the current graph

### 7. Platform / ops features

- FastAPI REST API with dependency injection
- PostgreSQL + Redis + Celery workers
- Configurable backends via `.env` / `configs/default.yaml`
- Docker Compose (CPU default; CUDA Dockerfile available)
- Tests, pre-commit, GitHub Actions CI

---

## Suitable images (important)

The default vision stack works best on **clean architectural floor plans**, not photographs of buildings or messy sketches.

### Recommended (best results)

| Attribute | Guidance |
| --- | --- |
| **Content** | Top-down **2D architectural floor plan** of an apartment / house / office |
| **Style** | Black (or dark) walls on white / light background; line drawing or rasterized CAD |
| **Orientation** | Orthographic top view (not perspective, not isometric if walls are thick/skewed) |
| **Contrast** | High contrast; walls clearly darker than free space |
| **Completeness** | Closed room outlines preferred; doors/windows as arcs, gaps, or symbols |
| **Labels** | Optional text labels (*Living*, *Kitchen*, *Bedroom*) help OCR / room naming |
| **Resolution** | Roughly **800×600 to 4000×4000** px; sharp, not heavily compressed |
| **File types** | PNG (preferred), JPG, WEBP, TIFF, BMP |

**Good examples**

- Scanned or exported plans from AutoCAD / Revit / ArchiCAD (as PNG)
- Dataset-style plans (RPLAN, CubiCasa5K-like drawings)
- Simple schematic plans with rectangular rooms and clear openings

### Acceptable (works, but noisier)

- Lightly shaded rooms (pastel fills) if wall lines remain clear
- Plans with furniture symbols (may create extra false walls/doors)
- Partially incomplete outlines (system may synthesize fallback rooms)

### Not suitable / poor results

| Avoid | Why |
| --- | --- |
| Photos of real rooms / interiors | No top-down wall topology |
| Exterior building photos / façades | Wrong modality |
| Hand sketches with faint pencil lines | Low contrast; detectors fail |
| Heavily cluttered marketing renders | Furniture/shadows dominate edges |
| Perspective 3D walkthrough frames | Geometry is not planar floor-plan |
| Tiny icons / thumbnails (&lt; ~400 px) | Not enough detail for walls/openings |
| Multi-page PDFs as one blob | Upload a single clear page/image instead |

### DXF instead of images

If you have CAD, prefer **`.dxf` upload** (`/upload/dxf`). Layer names like `A-WALL`, `A-DOOR`, `A-GLAZ`, `A-AREA` (or `WALL` / `DOOR` / `WINDOW` / `ROOM`) map more reliably than raster heuristics.

### Quick self-check before upload

Ask:

1. Can a human see rooms as closed shapes in under 2 seconds?
2. Are walls mostly continuous dark lines?
3. Is it a top-down plan (not a photo)?

If **yes** to all three → suitable for this app.

---

## Architecture

```mermaid
flowchart TB
  subgraph Input
    IMG[Floor Plan Image]
    DXF[CAD DXF]
    REQ[User Requirements]
  end

  subgraph Vision["Vision Module"]
    RD[Room Detector]
    WD[Wall Detector]
    DD[Door Detector]
    WIN[Window Detector]
    OCR[OCR]
  end

  subgraph GraphLayer["Scene Graph + GNN"]
    SGB[Scene Graph Builder]
    NX[NetworkX]
    PYG[PyTorch Geometric]
    GNN[GCN / SAGE / GAT]
  end

  subgraph Agents["LangGraph Agents"]
    VA[Vision Agent]
    GA[Graph Agent]
    PA[Planner Agent]
    GEOA[Geometry Agent]
    VALA[Validation Agent]
    EA[Export Agent]
  end

  subgraph Out
    SVG[SVG]
    DXFOUT[DXF]
    UI[Next.js UI]
  end

  IMG --> VA
  DXF --> CAD[DXF Parser]
  CAD --> SGB
  VA --> RD & WD & DD & WIN & OCR
  RD & WD & DD & WIN & OCR --> SGB
  SGB --> NX --> PYG --> GNN
  REQ --> PA
  GNN --> PA
  PA --> GEOA --> VALA --> EA
  EA --> SVG & DXFOUT
  UI --> IMG & REQ
  SVG --> UI
```

### Clean architecture layout

```text
project/
  app/
    api/           # FastAPI routes + DI
    services/      # Application services
    core/          # Settings, logging, errors
    schemas/       # Pydantic contracts
    vision/        # Detectors + OCR (ABC + factory)
    graph/         # Scene graph, PyG, GNN training
    geometry/      # Shapely engine + SVG
    cad/           # DXF parse/export
    llm/           # Ollama / OpenAI / Mock
    agents/        # LangGraph workflow + tools
    pipelines/     # Configurable orchestration
    database/      # SQLAlchemy + repositories
    workers/       # Celery tasks
  frontend/        # Next.js + React Flow + Three.js 3D preview
  configs/         # YAML pipeline config
  docker/          # Dockerfiles (CPU + CUDA)
  tests/           # Unit + integration
  scripts/         # Train / smoke utilities
  notebooks/       # Research walkthroughs
```

---

## Pipeline

```text
Image → Room Detection → OCR → Wall / Door / Window Detection
      → Scene Graph → GNN → LLM Reasoning → Agent Workflow
      → Layout Optimization → Geometry Validation → SVG / DXF Export
```

Every detector, GNN, and LLM backend is **replaceable via config / env** — no hardcoded model names or paths.

---

## Screenshots

| Upload + Analyze |  SVG Preview  | Scene Graph | 3D Preview |
| --- | --- | --- |
| ![upload placeholder](image_test/upload_placeholder.jpg) | ![svg preview](image_test/svg_preview.png) | ![scene graph](image_test//scene_graph.png) | ![3d preview](image_test/3d_preview.png) |

> Place real screenshots under `image_test/` when demoing.

---

## Tech stack

| Layer | Stack |
| --- | --- |
| CV | OpenCV, replaceable ViT/SAM/YOLO hooks, Albumentations-ready |
| Graphs | NetworkX, PyTorch Geometric (GCN / GraphSAGE / GAT) |
| Geometry | Shapely, svgwrite |
| CAD | ezdxf |
| LLM / Agents | Ollama (Qwen/Llama3), OpenAI, LangGraph, LlamaIndex-ready |
| API | FastAPI + DI + service/repository layers |
| Data | PostgreSQL, Redis, Celery |
| UI | Next.js, React Flow, Three.js 3D massing |
| Ops | Docker Compose, GitHub Actions, pre-commit, CUDA image |

---

## Installation

### Local (Python 3.11+)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

copy .env.example .env   # or: cp .env.example .env
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,ml,llm]"
pre-commit install
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

### Quick smoke test

```bash
python scripts/smoke_pipeline.py
pytest -q
```

---

## Usage

### UI (recommended)

1. `docker compose up --build` (or run API + `cd frontend && npm run dev`)
2. Open http://localhost:3000
3. Upload a **suitable floor-plan image** (see above)
4. Set requirements → **Analyze** → inspect SVG / scene graph / 3D
5. Optionally **Generate** with a design prompt

### Start API only

```bash
make api
# → http://localhost:8000/docs
```

### Example API flow

```bash
# 1) Upload image
curl -F "file=@floorplan.png" http://localhost:8000/api/v1/upload/image

# 2) Analyze (replace FILE_ID)
curl -X POST http://localhost:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d "{\"file_id\":\"FILE_ID\",\"requirements\":\"3 bedrooms, open kitchen\",\"run_agents\":true}"

# 3) Generate / optimize
curl -X POST http://localhost:8000/api/v1/generate \
  -H "Content-Type: application/json" \
  -d "{\"file_id\":\"FILE_ID\",\"prompt\":\"Improve natural lighting\"}"

# 4) Export
curl -X POST http://localhost:8000/api/v1/export/svg \
  -H "Content-Type: application/json" \
  -d "{\"file_id\":\"FILE_ID\"}"
```

### Train dummy GNN

```bash
python scripts/train_gnn.py --model gat --epochs 5 --device cpu
```

---

## Docker

CPU (default):

```bash
docker compose up --build
```

Services:

| Service | Port |
| --- | --- |
| API | http://localhost:8000 |
| Frontend | http://localhost:3000 |
| Postgres | 5432 |
| Redis | 6379 |
| Ollama | 11434 |

### GPU / CUDA

1. Switch API build to `docker/Dockerfile.api` in `docker-compose.yml`
2. Uncomment the `deploy.resources.reservations.devices` NVIDIA block
3. Set `DEVICE=cuda` in the environment
4. Ensure [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) is installed

```bash
# Pull an LLM into Ollama (optional)
docker compose exec ollama ollama pull qwen2.5:7b
```

---

## API documentation

Interactive OpenAPI: **http://localhost:8000/docs**

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Liveness + device/provider info |
| `POST` | `/upload/image` | Upload floor-plan image |
| `POST` | `/upload/dxf` | Upload DXF |
| `POST` | `/analyze` | Vision + OCR + scene graph + GNN (+ agents) |
| `POST` | `/generate` | LLM / agent layout optimization |
| `POST` | `/export/svg` | Export SVG |
| `POST` | `/export/dxf` | Export DXF |
| `GET` | `/export/download/{file}.{svg\|dxf}` | Download / preview export |
| `GET` | `/scene-graph?file_id=` | Fetch cached scene graph |

All routes are also mounted under `/api/v1/*`.

---

## Module design notes

### Vision

- Abstract `BaseDetector` / `BaseOCR`
- Independent Room / Wall / Door / Window detectors
- `VisionFactory` selects backends from env (`ROOM_DETECTOR_MODEL`, …)
- Heuristic OpenCV backends ship out-of-the-box; ViT / PaddleOCR stubs ready

### Scene graph

- Nodes: Room, Door, Window, Wall
- Edges: Adjacent, Connected, Contains, Distance
- NetworkX → PyTorch Geometric conversion with fixed feature dim

### GNN

- Architectures: `GCNModel`, `GraphSAGEModel`, `GATModel`
- `dataset.py`, `loss.py`, `metrics.py`, `training.py`, `evaluation.py`
- Synthetic apartment graphs for demo training

### Geometry

- Polygon validation, overlaps, area, bbox, adjacency, shortest path
- SVG rendering via `svgwrite`

### CAD

- Layer-mapped DXF extraction (`A-WALL`, `A-DOOR`, …)
- Scene-graph conversion + DXF export

### Agents

```text
Vision → Graph → Planner → Geometry → Validation → Export
```

LangGraph when available; identical pure-Python fallback otherwise. Each agent exposes tools in `app/agents/tools.py`.

### LLM

- Providers: `ollama` (Qwen/Llama3), `openai`, `mock`
- Query examples: *Optimize this floor plan*, *Add another bedroom*, *Improve natural lighting*

---

## Configuration

See `.env.example` and `configs/default.yaml`.

Key knobs:

```env
VISION_BACKEND=opencv_heuristic
GNN_MODEL=gcn
LLM_PROVIDER=ollama
LLM_MODEL=qwen2.5:7b
DEVICE=cpu
```

---

## Testing & quality

```bash
# Auto-format then lint + tests (recommended before every commit)
make format
make check

# Install git hooks (once) — blocks commit if ruff/pytest fail
make precommit-install

# Or run the full pre-commit suite manually
make precommit
```

`make check` mirrors CI: `ruff format --check`, `ruff check`, `mypy`, and `pytest`.

CI (GitHub Actions): ruff, mypy, pytest, frontend build, Docker image build.

---

## Datasets

| Dataset | Use |
| --- | --- |
| Synthetic graphs (`datasets/dummy` / `FloorPlanGraphDataset`) | GNN training demos |
| RPLAN / CubiCasa5K / LIFULL HOME'S | Future supervised room parsing |
| Custom DXF corpora | CAD understanding fine-tunes |

This prototype intentionally ships with heuristics + synthetic data so the full stack runs without multi-GB weights.

---

## Research ideas / future work

1. **ViT + SAM hybrid** room segmentation with grounding prompts
2. **Heterogeneous GNNs** with typed edges (door-mediated connectivity)
3. **Differentiable layout optimization** constrained by Shapely validity
4. **IFC / BIM** round-trip via `ifcopenshell`
5. **Retrieval-augmented design** over prior approved floor plans (LlamaIndex)
6. **Multi-agent debate** (code vs. fire egress vs. daylight specialists)
7. **Active learning** loop from architect corrections
8. **Diffusion / layout transformers** for generative redesign
9. **Online GNN fine-tuning** from production feedback
10. Richer **3D BIM extrusion** (Open3D / IFC) beyond massing boxes

---

## License

MIT — research / interview portfolio use encouraged.
