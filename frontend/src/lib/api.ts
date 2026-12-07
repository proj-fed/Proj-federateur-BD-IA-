import type { Health } from "./types";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export async function fetchHealth(signal?: AbortSignal): Promise<Health> {
  const r = await fetch(`${API_URL}/api/v1/health`, { signal, cache: "no-store" });
  if (!r.ok) throw new Error(`health ${r.status}`);
  return r.json();
}

/** Cross-encoder logits are unbounded; a sigmoid maps them to 0..1 for the gauge. */
export function scoreToUnit(score: number): number {
  return 1 / (1 + Math.exp(-score / 2));
}
