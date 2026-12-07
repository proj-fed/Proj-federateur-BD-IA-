"use client";

import { LEVEL_COLOR, LEVEL_TEXT, pct, relevanceLevel } from "@/lib/api";
import type { ChatStatus, Latency, Telemetry } from "@/lib/types";

const fmt = (ms: number | null | undefined) =>
  ms == null ? "–" : ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`;

const STATUS: Record<ChatStatus, { label: string; dot: string }> = {
  idle: { label: "Ready", dot: "bg-slate-400" },
  loading: { label: "Working…", dot: "bg-amber-400 animate-pulse" },
  streaming: { label: "Streaming", dot: "bg-sky-500 animate-pulse" },
  error: { label: "Error", dot: "bg-red-500" },
};

/**
 * Analytics of the last answer: TTFT and total latency (measured in the browser), throughput,
 * mean relevance gauge (green > 85 %, amber 70-85 %, red < 70 %) and the latency per stage.
 */
export function TelemetryBar({ status, telemetry }: { status: ChatStatus; telemetry: Telemetry | null }) {
  const t = telemetry;
  const level = t?.avgRelevance != null ? relevanceLevel(t.avgRelevance) : null;
  return (
    <div className="border-t border-slate-200 bg-slate-50/80 px-4 py-2 text-xs text-slate-600 backdrop-blur dark:border-slate-800 dark:bg-slate-900/80 dark:text-slate-400">
      <div className="flex flex-wrap items-center gap-x-5 gap-y-1">
        <span className="flex items-center gap-1.5 font-medium" data-testid="chat-status">
          <span className={`h-2 w-2 rounded-full ${STATUS[status].dot}`} />
          {STATUS[status].label}
        </span>
        <Metric label="TTFT" value={fmt(t?.clientTtftMs)} hint="time to first token, measured in the browser" />
        <Metric label="Total" value={fmt(t?.clientTotalMs)} hint="request sent → last token (retrieval + rerank + generation)" />
        <Metric label="Speed" value={t?.tokensPerSec ? `${t.tokensPerSec.toFixed(1)} tok/s` : "–"} hint="tokens generated per second" />
        <span className="flex items-center gap-2" title="mean relevance of the chunks sent to the model (cross-encoder, normalized)">
          Confidence
          <span className="h-1.5 w-24 rounded-full bg-slate-200 dark:bg-slate-700">
            <span
              className={`block h-1.5 rounded-full transition-all duration-500 ${level ? LEVEL_COLOR[level] : ""}`}
              style={{ width: `${Math.round((t?.avgRelevance ?? 0) * 100)}%` }}
            />
          </span>
          <span className={`font-mono ${level ? LEVEL_TEXT[level] : ""}`}>{t?.avgRelevance != null ? pct(t.avgRelevance) : "–"}</span>
        </span>
      </div>
      {t?.server && <StageHistogram latency={t.server} />}
    </div>
  );
}

function Metric({ label, value, hint }: { label: string; value: string; hint: string }) {
  return (
    <span title={hint}>
      {label} <span className="font-mono text-slate-900 dark:text-slate-100">{value}</span>
    </span>
  );
}

/** Latency per stage, as one stacked bar (server measures). */
function StageHistogram({ latency }: { latency: Latency }) {
  const ttft = latency.ttft_ms ?? 0;
  const stages = [
    { name: "Encoding", ms: latency.embed_ms ?? 0, color: "bg-violet-400" },
    { name: "Dense (Qdrant)", ms: latency.dense_ms ?? 0, color: "bg-sky-400" },
    { name: "BM25 (Qdrant)", ms: latency.sparse_ms ?? 0, color: "bg-cyan-400" },
    { name: "Cross-encoder", ms: latency.rerank_ms, color: "bg-amber-400" },
    { name: "LLM to first token", ms: Math.max(0, ttft - latency.retrieval_ms - latency.rerank_ms), color: "bg-rose-400" },
    { name: "LLM streaming", ms: Math.max(0, latency.total_ms - ttft), color: "bg-emerald-400" },
  ].filter((s) => s.ms > 0);
  const total = stages.reduce((a, s) => a + s.ms, 0) || 1;
  return (
    <div className="mt-1.5 flex items-center gap-2" aria-label="latency per stage">
      <div className="flex h-2 flex-1 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-700">
        {stages.map((s) => (
          <span key={s.name} className={`${s.color} h-2 transition-all duration-500`} style={{ width: `${(s.ms / total) * 100}%` }}
                title={`${s.name}: ${fmt(s.ms)}`} />
        ))}
      </div>
      <span className="hidden flex-wrap gap-x-2 lg:flex">
        {stages.map((s) => (
          <span key={s.name} className="flex items-center gap-1">
            <span className={`h-2 w-2 rounded-sm ${s.color}`} />{s.name} {fmt(s.ms)}
          </span>
        ))}
      </span>
    </div>
  );
}
