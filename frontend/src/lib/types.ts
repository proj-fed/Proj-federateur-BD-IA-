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
}

export interface Latency {
  retrieval_ms: number;
  rerank_ms: number;
  ttft_ms: number | null;
  generation_ms: number;
  total_ms: number;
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
  session_id: string | null;
  query_id: number | null;
}

export interface ErrorEvent {
  type: "error";
  stage: "retrieval" | "generation";
  message: string;
}

export type RagEvent = SourcesEvent | TokenEvent | DoneEvent | ErrorEvent;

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
  avgScore: number | null;
  bestScore: number | null;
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
  telemetry: Telemetry;
}

export type Message = UserMessage | AssistantMessage;
