"use client";

import { useEffect } from "react";

import { LEVEL_COLOR, documentUrl, pct, relevance, relevanceLevel } from "@/lib/api";
import type { SourceChunk } from "@/lib/types";

interface Props {
  question: string;
  sources: SourceChunk[];
  citedIds: string[];
  active: number | null;
  onSelect: (index: number) => void;
  onClose: () => void;
}

const TITLES: Record<string, string> = {
  "2017-F-150-Owners-Manual-English.pdf": "Ford F-150 2017 Owner's Manual (English)",
  "2017-F-150-Owners-Manual-French.pdf": "Ford F-150 2017 Guide du propriétaire (français)",
  "obd_codes.json": "OBD-II diagnostic trouble codes",
};

function exportEvidence(question: string, s: SourceChunk) {
  const evidence = {
    question,
    source: s.source,
    title: s.doc_title ?? TITLES[s.source] ?? s.source,
    page: s.page,
    chunk_id: s.chunk_id,
    document_sha256: s.doc_sha256,
    ingested_at: s.ingested_at,
    rerank_score: s.rerank_score,
    relevance: Number(relevance(s.rerank_score).toFixed(4)),
    cosine_similarity: s.dense_score,
    text: s.text,
    exported_at: new Date().toISOString(),
  };
  const blob = new Blob([JSON.stringify(evidence, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `evidence_${s.chunk_id}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

/** Side panel: the full chunk an answer was generated from, its metadata and scores. */
export function SourceDrawer({ question, sources, citedIds, active, onSelect, onClose }: Props) {
  const open = active !== null;
  const s = open ? sources[active] : null;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const rel = s ? relevance(s.rerank_score) : 0;
  return (
    <>
      <div
        className={`fixed inset-0 z-30 bg-black/30 transition-opacity duration-200 md:hidden ${open ? "opacity-100" : "pointer-events-none opacity-0"}`}
        onClick={onClose}
      />
      <aside
        aria-hidden={!open}
        aria-label="Source inspection"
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
            <p className="text-sm font-semibold text-slate-900 dark:text-slate-100">{s.doc_title ?? TITLES[s.source] ?? s.source}</p>
            <p className="mt-0.5 text-sm text-slate-500">
              {s.page ? `Page ${s.page}` : `Code ${s.chunk_id}`} · {s.language.toUpperCase()} · {s.doc_type === "obd_code" ? "OBD-II code" : "Owner's manual"}
              {citedIds.includes(s.chunk_id) && <span className="ml-2 rounded bg-emerald-100 px-1.5 py-0.5 text-xs text-emerald-800 dark:bg-emerald-900/40 dark:text-emerald-300">cited</span>}
            </p>

            <div className="mt-4">
              <div className="flex justify-between text-xs text-slate-500">
                <span>Relevance (cross-encoder)</span>
                <span className="font-mono">{pct(rel)} · logit {s.rerank_score.toFixed(2)}</span>
              </div>
              <div className="mt-1 h-2 rounded-full bg-slate-200 dark:bg-slate-800">
                <div className={`h-2 rounded-full transition-all duration-500 ${LEVEL_COLOR[relevanceLevel(rel)]}`} style={{ width: pct(rel).replace(" ", "") }} />
              </div>
            </div>

            <dl className="mt-4 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
              <dt className="text-slate-500">File</dt><dd className="break-all font-mono">{s.source}</dd>
              <dt className="text-slate-500">Chunk</dt><dd className="break-all font-mono">{s.chunk_id}</dd>
              <dt className="text-slate-500">Cosine</dt><dd className="font-mono">{s.dense_score != null ? s.dense_score.toFixed(3) : "– (found by BM25 or code lookup)"}</dd>
              <dt className="text-slate-500">Rank</dt><dd className="font-mono">{s.hybrid_rank ? `#${s.hybrid_rank} after RRF → #${s.rank} after rerank` : `#${s.rank}`}</dd>
              <dt className="text-slate-500">Ingested</dt><dd className="font-mono">{s.ingested_at ? new Date(s.ingested_at).toLocaleString() : "–"}</dd>
              <dt className="text-slate-500">SHA-256</dt><dd className="break-all font-mono" title="hash of the source file at ingestion">{s.doc_sha256 ?? "–"}</dd>
            </dl>

            <div className="mt-4 flex gap-2">
              <a href={documentUrl(s.source, s.page)} target="_blank" rel="noreferrer"
                 className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-medium transition hover:border-sky-400 hover:text-sky-700 dark:border-slate-700">
                Open {s.page ? `PDF at p.${s.page}` : "document"} ↗
              </a>
              <button onClick={() => exportEvidence(question, s)}
                      className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-medium transition hover:border-sky-400 hover:text-sky-700 dark:border-slate-700">
                Export evidence (JSON)
              </button>
            </div>

            <blockquote className="mt-5 whitespace-pre-wrap rounded-lg border-l-4 border-sky-400 bg-slate-50 p-4 text-sm leading-relaxed text-slate-700 dark:bg-slate-800/60 dark:text-slate-200">
              {s.text}
            </blockquote>
          </div>
        )}
      </aside>
    </>
  );
}
