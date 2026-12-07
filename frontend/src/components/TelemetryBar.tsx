"use client";

import { scoreToUnit } from "@/lib/api";
import type { ChatStatus, Telemetry } from "@/lib/types";

const fmt = (ms: number | null | undefined) =>
  ms == null ? "–" : ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`;

const STATUS: Record<ChatStatus, { label: string; dot: string }> = {
  idle: { label: "Ready", dot: "bg-slate-400" },
  loading: { label: "Searching the manuals…", dot: "bg-amber-400 animate-pulse" },
  streaming: { label: "Answering…", dot: "bg-sky-500 animate-pulse" },
  error: { label: "Error", dot: "bg-red-500" },
};

/** Live measures of the last answer: TTFT, total latency, stages, average reranker score. */
export function TelemetryBar({ status, telemetry }: { status: ChatStatus; telemetry: Telemetry | null }) {
  const t = telemetry;
  const gauge = t?.avgScore != null ? scoreToUnit(t.avgScore) : null;
  return (
    <div className="flex flex-wrap items-center gap-x-5 gap-y-1 border-t border-slate-200 bg-slate-50/80 px-4 py-2 text-xs text-slate-600 backdrop-blur dark:border-slate-800 dark:bg-slate-900/80 dark:text-slate-400">
      <span className="flex items-center gap-1.5 font-medium" data-testid="chat-status">
        <span className={`h-2 w-2 rounded-full ${STATUS[status].dot}`} />
        {STATUS[status].label}
      </span>
      <Metric label="TTFT" value={fmt(t?.clientTtftMs)} hint="time to first token, measured in the browser" />
      <Metric label="Total" value={fmt(t?.clientTotalMs)} hint="request sent → last token" />
      <Metric label="Search" value={fmt(t?.server?.retrieval_ms)} hint="hybrid search (server)" />
      <Metric label="Rerank" value={fmt(t?.server?.rerank_ms)} hint="cross-encoder (server)" />
      <span className="flex items-center gap-2" title="average cross-encoder score of the chunks sent to the model">
        Avg score
        <span className="h-1.5 w-20 rounded-full bg-slate-200 dark:bg-slate-700">
          <span
            className={`block h-1.5 rounded-full transition-all duration-500 ${gauge == null ? "" : gauge > 0.6 ? "bg-emerald-500" : gauge > 0.35 ? "bg-amber-400" : "bg-red-400"}`}
            style={{ width: `${Math.round((gauge ?? 0) * 100)}%` }}
          />
        </span>
        <span className="font-mono">{t?.avgScore != null ? t.avgScore.toFixed(2) : "–"}</span>
      </span>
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
