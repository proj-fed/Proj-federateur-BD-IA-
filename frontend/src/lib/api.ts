import type { Health } from "./types";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export async function fetchHealth(signal?: AbortSignal): Promise<Health> {
  const r = await fetch(`${API_URL}/api/v1/health`, { signal, cache: "no-store" });
  if (!r.ok) throw new Error(`health ${r.status}`);
  return r.json();
}

export async function sendFeedback(queryId: number, rating: 1 | -1): Promise<void> {
  const r = await fetch(`${API_URL}/api/v1/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query_id: queryId, rating }),
  });
  if (!r.ok) throw new Error(`feedback ${r.status}`);
}

/** Link to the source document, opened at the cited page for a PDF. */
export function documentUrl(source: string, page: number | null): string {
  const base = `${API_URL}/api/v1/documents/${encodeURIComponent(source)}`;
  return page ? `${base}#page=${page}` : base;
}

/**
 * Cross-encoder scores are logits (unbounded). The sigmoid maps them to a 0..1 relevance,
 * shown as a percentage: +2 -> 88 %, 0 -> 50 %, -2 -> 12 %.
 */
export function relevance(score: number): number {
  return 1 / (1 + Math.exp(-score));
}

/** Gauge colours of the analytics panel: green > 0.85, amber 0.70-0.85, red < 0.70. */
export function relevanceLevel(r: number): "high" | "medium" | "low" {
  return r > 0.85 ? "high" : r >= 0.7 ? "medium" : "low";
}

export const LEVEL_COLOR = { high: "bg-emerald-500", medium: "bg-amber-400", low: "bg-red-500" } as const;
export const LEVEL_TEXT = { high: "text-emerald-600", medium: "text-amber-600", low: "text-red-600" } as const;

export const pct = (r: number) => `${Math.round(r * 100)} %`;
