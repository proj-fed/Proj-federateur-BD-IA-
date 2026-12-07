"use client";

import { useEffect } from "react";

import { scoreToUnit } from "@/lib/api";
import type { SourceChunk } from "@/lib/types";

interface Props {
  sources: SourceChunk[];
  citedIds: string[];
  active: number | null;
  onSelect: (index: number) => void;
  onClose: () => void;
}

/** Side panel with the chunks the answer was generated from: text, file, page, reranker score. */
export function SourceDrawer({ sources, citedIds, active, onSelect, onClose }: Props) {
  const open = active !== null;
  const s = open ? sources[active] : null;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <>
      <div
        className={`fixed inset-0 z-30 bg-black/30 transition-opacity duration-200 md:hidden ${open ? "opacity-100" : "pointer-events-none opacity-0"}`}
        onClick={onClose}
      />
      <aside
        aria-hidden={!open}
        className={`fixed right-0 top-0 z-40 flex h-full w-full max-w-md flex-col border-l border-slate-200 bg-white shadow-2xl transition-transform duration-300 ease-out dark:border-slate-800 dark:bg-slate-900 ${open ? "translate-x-0" : "translate-x-full"}`}
      >
        <header className="flex items-center justify-between border-b border-slate-200 px-5 py-4 dark:border-slate-800">
          <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-500">Sources</h2>
          <button onClick={onClose} className="rounded-md px-2 py-1 text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800" aria-label="Close sources">✕</button>
        </header>
        <nav className="flex flex-wrap gap-2 border-b border-slate-200 px-5 py-3 dark:border-slate-800">
          {sources.map((src, i) => (
            <button
              key={src.chunk_id}
              onClick={() => onSelect(i)}
              className={`citation-badge ${i === active ? "citation-badge--active" : ""} ${citedIds.includes(src.chunk_id) ? "" : "opacity-60"}`}
              title={citedIds.includes(src.chunk_id) ? "cited in the answer" : "sent to the model, not cited"}
            >
              {i + 1}
            </button>
          ))}
        </nav>
        {s && (
          <div className="flex-1 overflow-y-auto px-5 py-4">
            <p className="break-all text-sm font-medium text-slate-900 dark:text-slate-100">{s.source}</p>
            <p className="mt-1 text-sm text-slate-500">
              {s.page ? `Page ${s.page}` : `Code ${s.chunk_id}`} · {s.language.toUpperCase()} · {s.doc_type === "obd_code" ? "OBD-II code" : "Owner's manual"}
              {citedIds.includes(s.chunk_id) && <span className="ml-2 rounded bg-emerald-100 px-1.5 py-0.5 text-xs text-emerald-800 dark:bg-emerald-900/40 dark:text-emerald-300">cited</span>}
            </p>
            <div className="mt-4">
              <div className="flex justify-between text-xs text-slate-500">
                <span>Reranker score</span>
                <span className="font-mono">{s.rerank_score.toFixed(2)}</span>
              </div>
              <div className="mt-1 h-2 rounded-full bg-slate-200 dark:bg-slate-800">
                <div className="h-2 rounded-full bg-sky-500 transition-all duration-500" style={{ width: `${Math.round(scoreToUnit(s.rerank_score) * 100)}%` }} />
              </div>
            </div>
            <blockquote className="mt-5 whitespace-pre-wrap rounded-lg bg-slate-50 p-4 text-sm leading-relaxed text-slate-700 dark:bg-slate-800/60 dark:text-slate-200">
              {s.text}
            </blockquote>
          </div>
        )}
      </aside>
    </>
  );
}
