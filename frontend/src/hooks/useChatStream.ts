"use client";

import { fetchEventSource } from "@microsoft/fetch-event-source";
import { useCallback, useEffect, useRef, useState } from "react";

import { API_URL, relevance, sendFeedback } from "@/lib/api";
import type {
  AssistantMessage, ChatStatus, DoneEvent, ErrorEvent, Language, Message, SourcesEvent, StatusEvent,
  Telemetry, TokenEvent,
} from "@/lib/types";

class FatalError extends Error {}

const emptyTelemetry: Telemetry = {
  clientTtftMs: null, clientTotalMs: null, server: null, avgRelevance: null, bestRelevance: null,
  tokens: 0, tokensPerSec: null,
};

const newId = () => Math.random().toString(36).slice(2, 10);

/**
 * Streams an answer from POST /api/v1/chat/stream (Server-Sent Events, via fetch-event-source
 * because EventSource cannot send a POST body).
 *
 * Rendering: tokens are accumulated in a ref and flushed to React state at most once per
 * animation frame (requestAnimationFrame), so 40 tokens/s cost ~one render per frame instead
 * of one render per token.
 *
 * status: idle -> loading (request sent, pipeline running: guardrail, retrieval, rerank)
 * -> streaming (tokens) -> idle, or error. stop() aborts the request with an AbortController:
 * the server sees the disconnect and stops the LLM generation.
 */
export function useChatStream() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [status, setStatus] = useState<ChatStatus>("idle");
  const [error, setError] = useState<string | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const controller = useRef<AbortController | null>(null);
  const lastRequest = useRef<{ question: string; language: Language } | null>(null);
  const buffer = useRef("");
  const frame = useRef<number | null>(null);
  const streamingId = useRef<string | null>(null);

  const patch = useCallback((id: string, f: (m: AssistantMessage) => AssistantMessage) => {
    setMessages((ms) => ms.map((m) => (m.id === id && m.role === "assistant" ? f(m) : m)));
  }, []);

  /** Move the buffered tokens into the message (called once per animation frame). */
  const flush = useCallback(() => {
    frame.current = null;
    const id = streamingId.current;
    const text = buffer.current;
    if (!id || !text) return;
    buffer.current = "";
    patch(id, (m) => ({ ...m, content: m.content + text }));
  }, [patch]);

  const cancelFrame = useCallback(() => {
    if (frame.current !== null) cancelAnimationFrame(frame.current);
    frame.current = null;
  }, []);

  useEffect(() => () => cancelFrame(), [cancelFrame]);

  const send = useCallback(async (question: string, language: Language = "auto") => {
    const q = question.trim();
    if (q.length < 3 || controller.current) return;
    lastRequest.current = { question: q, language };
    const ctrl = new AbortController();
    controller.current = ctrl;
    const assistantId = newId();
    streamingId.current = assistantId;
    buffer.current = "";
    setMessages((ms) => [
      ...ms,
      { id: newId(), role: "user", content: q },
      { id: assistantId, role: "assistant", question: q, content: "", sources: [], done: null,
        error: null, stopped: false, stage: null, feedback: null, telemetry: { ...emptyTelemetry } },
    ]);
    setError(null);
    setStatus("loading");
    const t0 = performance.now();
    let firstToken: number | null = null;
    let tokens = 0;

    try {
      await fetchEventSource(`${API_URL}/api/v1/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        body: JSON.stringify({ question: q, language, ...(sessionId ? { session_id: sessionId } : {}) }),
        signal: ctrl.signal,
        openWhenHidden: true,
        async onopen(res) {
          if (res.ok && res.headers.get("content-type")?.startsWith("text/event-stream")) {
            const sid = res.headers.get("x-session-id");
            if (sid) setSessionId(sid);
            return;
          }
          let detail = `HTTP ${res.status}`;
          try {
            const body = await res.json();
            if (Array.isArray(body.detail)) {
              detail = body.detail.map((d: { msg: string }) => d.msg).join("; ");
            } else if (body.detail) {
              detail = String(body.detail);
            }
          } catch { /* not JSON */ }
          throw new FatalError(detail);
        },
        onmessage(ev) {
          if (!ev.data) return;
          const data = JSON.parse(ev.data);
          switch (ev.event) {
            case "status": {
              const e = data as StatusEvent;
              patch(assistantId, (m) => ({ ...m, stage: e.stage }));
              break;
            }
            case "sources": {
              const e = data as SourcesEvent;
              const rel = e.sources.map((s) => relevance(s.rerank_score));
              patch(assistantId, (m) => ({
                ...m, sources: e.sources,
                telemetry: {
                  ...m.telemetry,
                  avgRelevance: rel.length ? rel.reduce((a, b) => a + b, 0) / rel.length : null,
                  bestRelevance: rel.length ? Math.max(...rel) : null,
                },
              }));
              break;
            }
            case "token": {
              const e = data as TokenEvent;
              tokens += 1;
              if (firstToken === null) {
                firstToken = performance.now();
                const ttft = firstToken - t0;
                patch(assistantId, (m) => ({ ...m, telemetry: { ...m.telemetry, clientTtftMs: ttft } }));
                setStatus("streaming");
              }
              buffer.current += e.content;
              if (frame.current === null) frame.current = requestAnimationFrame(flush);
              break;
            }
            case "done": {
              const e = data as DoneEvent;
              cancelFrame();
              buffer.current = "";
              const end = performance.now();
              const genSeconds = firstToken !== null ? (end - firstToken) / 1000 : 0;
              patch(assistantId, (m) => ({
                ...m, content: e.answer, done: e, stage: null,
                telemetry: {
                  ...m.telemetry, server: e.latency, clientTotalMs: end - t0,
                  tokens: e.output_tokens ?? tokens,
                  tokensPerSec: genSeconds > 0 ? (e.output_tokens ?? tokens) / genSeconds : null,
                },
              }));
              if (e.session_id) setSessionId(e.session_id);
              break;
            }
            case "error": {
              const e = data as ErrorEvent;
              throw new FatalError(`${e.stage === "retrieval" ? "Search" : "Generation"} unavailable (${e.message})`);
            }
          }
        },
        onclose() {
          // normal end of the stream after "done"; do not reconnect
          throw new FatalError("__closed__");
        },
        onerror(err) {
          throw err instanceof FatalError ? err : new FatalError("Cannot reach the API");
        },
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (msg !== "__closed__" && !ctrl.signal.aborted) {
        cancelFrame();
        flush();
        patch(assistantId, (m) => ({ ...m, error: msg, stage: null }));
        setError(msg);
        setStatus("error");
      }
    } finally {
      controller.current = null;
    }
    // fetchEventSource resolves (does not throw) when the signal is aborted: Stop lands here
    if (ctrl.signal.aborted) {
      cancelFrame();
      flush();
      patch(assistantId, (m) => ({ ...m, stopped: true, stage: null }));
    }
    streamingId.current = null;
    setStatus((s) => (s === "loading" || s === "streaming" ? "idle" : s));
  }, [patch, flush, cancelFrame, sessionId]);

  const stop = useCallback(() => {
    controller.current?.abort();
  }, []);

  const retry = useCallback(() => {
    const last = lastRequest.current;
    if (!last) return;
    // drop the failed exchange, then ask again
    setMessages((ms) => (ms.length >= 2 ? ms.slice(0, -2) : ms));
    void send(last.question, last.language);
  }, [send]);

  const reset = useCallback(() => {
    controller.current?.abort();
    setMessages([]);
    setSessionId(null);
    setError(null);
    setStatus("idle");
  }, []);

  const dismissError = useCallback(() => {
    setError(null);
    setStatus((s) => (s === "error" ? "idle" : s));
  }, []);

  const rate = useCallback(async (messageId: string, queryId: number, rating: 1 | -1) => {
    patch(messageId, (m) => ({ ...m, feedback: rating }));
    try {
      await sendFeedback(queryId, rating);
    } catch {
      patch(messageId, (m) => ({ ...m, feedback: null }));
      setError("Feedback not saved");
    }
  }, [patch]);

  return { messages, status, error, sessionId, send, stop, retry, reset, dismissError, rate };
}
