"use client";

import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
  type WheelEvent,
} from "react";

type Props = {
  url: string | null;
};

const MIN_ZOOM = 0.35;
const MAX_ZOOM = 5;
const ZOOM_STEP = 0.15;

export function SvgPreview({ url }: Props) {
  const [markup, setMarkup] = useState<string | null>(null);
  const [status, setStatus] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [error, setError] = useState<string | null>(null);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const dragRef = useRef<{
    active: boolean;
    startX: number;
    startY: number;
    originX: number;
    originY: number;
    pointerId: number | null;
  }>({ active: false, startX: 0, startY: 0, originX: 0, originY: 0, pointerId: null });

  useEffect(() => {
    if (!url) {
      setMarkup(null);
      setStatus("idle");
      setError(null);
      setZoom(1);
      setPan({ x: 0, y: 0 });
      return;
    }

    const svgUrl = url;
    let cancelled = false;
    const controller = new AbortController();

    async function load() {
      setStatus("loading");
      setError(null);
      setZoom(1);
      setPan({ x: 0, y: 0 });
      try {
        const res = await fetch(svgUrl, { signal: controller.signal, mode: "cors" });
        if (!res.ok) {
          throw new Error(`SVG download failed (${res.status})`);
        }
        const text = await res.text();
        if (!text.includes("<svg")) {
          throw new Error("Response is not valid SVG");
        }
        if (!cancelled) {
          setMarkup(text);
          setStatus("ready");
        }
      } catch (err) {
        if (cancelled || (err instanceof DOMException && err.name === "AbortError")) return;
        setMarkup(null);
        setStatus("error");
        setError(err instanceof Error ? err.message : "Failed to load SVG");
      }
    }

    void load();
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [url]);

  const clampZoom = useCallback((value: number) => {
    return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, Math.round(value * 100) / 100));
  }, []);

  const onWheel = useCallback(
    (event: WheelEvent<HTMLDivElement>) => {
      event.preventDefault();
      const delta = event.deltaY > 0 ? -ZOOM_STEP : ZOOM_STEP;
      setZoom((z) => clampZoom(z + delta));
    },
    [clampZoom]
  );

  const onPointerDown = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return;
    const el = viewportRef.current;
    if (!el) return;
    el.setPointerCapture(event.pointerId);
    dragRef.current = {
      active: true,
      startX: event.clientX,
      startY: event.clientY,
      originX: pan.x,
      originY: pan.y,
      pointerId: event.pointerId,
    };
    el.classList.add("is-panning");
  }, [pan.x, pan.y]);

  const onPointerMove = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag.active) return;
    setPan({
      x: drag.originX + (event.clientX - drag.startX),
      y: drag.originY + (event.clientY - drag.startY),
    });
  }, []);

  const endPan = useCallback((event?: ReactPointerEvent<HTMLDivElement> | ReactMouseEvent) => {
    const drag = dragRef.current;
    if (!drag.active) return;
    drag.active = false;
    const el = viewportRef.current;
    if (el && drag.pointerId != null) {
      try {
        el.releasePointerCapture(drag.pointerId);
      } catch {
        /* already released */
      }
      el.classList.remove("is-panning");
    }
    drag.pointerId = null;
    if (event) event.preventDefault();
  }, []);

  const resetView = useCallback(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, []);

  if (!url || status === "idle") {
    return <span>SVG preview appears after analysis / export.</span>;
  }

  if (status === "loading") {
    return <span>Loading SVG preview…</span>;
  }

  if (status === "error") {
    return (
      <div className="preview-error">
        <p>{error}</p>
        <a href={url ?? "#"} target="_blank" rel="noreferrer">
          Open SVG in new tab
        </a>
      </div>
    );
  }

  return (
    <div className="svg-preview-shell">
      <div className="svg-zoom-bar">
        <button type="button" className="secondary" onClick={() => setZoom((z) => clampZoom(z - ZOOM_STEP))}>
          −
        </button>
        <span>{Math.round(zoom * 100)}%</span>
        <button type="button" className="secondary" onClick={() => setZoom((z) => clampZoom(z + ZOOM_STEP))}>
          +
        </button>
        <button type="button" className="secondary" onClick={resetView}>
          Reset
        </button>
        <span className="svg-hint">Scroll = zoom · Drag = move</span>
      </div>
      <div
        className="svg-viewport"
        ref={viewportRef}
        onWheel={onWheel}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={endPan}
        onPointerCancel={endPan}
        onDoubleClick={resetView}
      >
        <div
          className="svg-inline"
          style={{
            transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
            transformOrigin: "center center",
          }}
          dangerouslySetInnerHTML={{ __html: markup || "" }}
        />
      </div>
    </div>
  );
}
