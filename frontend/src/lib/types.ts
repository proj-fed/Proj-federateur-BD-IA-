// Mirrors of the backend Pydantic models (backend/app/schemas.py).

export type Language = "auto" | "en" | "fr";

export interface SourceChunk {
  rank: number;
  chunk_id: string;
  text: string;
  source: string;
  page: number | null;
  doc_type: string;
  language: string;
  rerank_score: number;
  dense_score: number | null;
  hybrid_rank: number | null;
  doc_id: string | null;
  doc_title: string | null;
  doc_sha256: string | null;
  ingested_at: string | null;
}

export interface Latency {
  retrieval_ms: number;
  rerank_ms: number;
  ttft_ms: number | null;
  generation_ms: number;
  total_ms: number;
  embed_ms: number | null;
  dense_ms: number | null;
  sparse_ms: number | null;
}

export type Stage = "guardrail" | "cache" | "retrieval" | "rerank" | "generation";

export interface StatusEvent {
  type: "status";
  stage: Stage;
}

export interface SourcesEvent {
  type: "sources";
  language: string;
  sources: SourceChunk[];
}

export interface TokenEvent {
  type: "token";
  content: string;
}

export interface DoneEvent {
  type: "done";
  answer: string;
  language: string;
  refused: boolean;
  llm_called: boolean;
  cited_chunk_ids: string[];
  latency: Latency;
  input_tokens: number | null;
  output_tokens: number | null;
  model: string | null;
  cost_usd: number | null;
  cached: boolean;
  cache_similarity: number | null;
  blocked: string | null;
  session_id: string | null;
  query_id: number | null;
}

export interface ErrorEvent {
  type: "error";
  stage: "retrieval" | "generation";
  message: string;
}

export type RagEvent = StatusEvent | SourcesEvent | TokenEvent | DoneEvent | ErrorEvent;

export interface Health {
  status: "ok" | "degraded";
  qdrant: string;
  postgres: string;
  ollama: string;
}

/** Client-side measures, next to the server latencies of the `done` event. */
export interface Telemetry {
  clientTtftMs: number | null;
  clientTotalMs: number | null;
  server: Latency | null;
  /** mean / best normalized cross-encoder relevance of the chunks sent to the model (0..1) */
  avgRelevance: number | null;
  bestRelevance: number | null;
  tokens: number;
  tokensPerSec: number | null;
}

export type ChatStatus = "idle" | "loading" | "streaming" | "error";

export interface UserMessage {
  id: string;
  role: "user";
  content: string;
}

export interface AssistantMessage {
  id: string;
  role: "assistant";
  question: string;
  content: string;
  sources: SourceChunk[];
  done: DoneEvent | null;
  error: string | null;
  stopped: boolean;
  stage: Stage | null;
  feedback: 1 | -1 | null;
  telemetry: Telemetry;
}

export type Message = UserMessage | AssistantMessage;
