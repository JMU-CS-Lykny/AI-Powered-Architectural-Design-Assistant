"use client";

import { useEffect, useState } from "react";

type Props = {
  url: string | null;
};

export function SvgPreview({ url }: Props) {
  const [markup, setMarkup] = useState<string | null>(null);
  const [status, setStatus] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!url) {
      setMarkup(null);
      setStatus("idle");
      setError(null);
      return;
    }

    const svgUrl = url;
    let cancelled = false;
    const controller = new AbortController();

    async function load() {
      setStatus("loading");
      setError(null);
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
    <div
      className="svg-inline"
      // SVG is produced by our own exporter — safe to inline for reliable preview.
      dangerouslySetInnerHTML={{ __html: markup || "" }}
    />
  );
}