"use client";

import { fetchEventSource } from "@microsoft/fetch-event-source";
import { useCallback, useRef, useState } from "react";

import { API_URL } from "@/lib/api";
import type {
  AssistantMessage, ChatStatus, DoneEvent, ErrorEvent, Language, Message, SourcesEvent, Telemetry,
  TokenEvent,
} from "@/lib/types";

class FatalError extends Error {}

const emptyTelemetry: Telemetry = {
  clientTtftMs: null, clientTotalMs: null, server: null, avgScore: null, bestScore: null,
};

const newId = () => Math.random().toString(36).slice(2, 10);

/**
 * Streams an answer from POST /api/v1/chat/stream (Server-Sent Events, via fetch-event-source
 * because EventSource cannot send a POST body).
 *
 * status: idle -> loading (request sent, waiting for the sources) -> streaming (tokens) -> idle,
 * or error. stop() aborts the request with an AbortController: the server sees the disconnect
 * and stops generating.
 */
export function useChatStream() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [status, setStatus] = useState<ChatStatus>("idle");
  const [error, setError] = useState<string | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const controller = useRef<AbortController | null>(null);
  const lastRequest = useRef<{ question: string; language: Language } | null>(null);

  const patch = useCallback((id: string, f: (m: AssistantMessage) => AssistantMessage) => {
    setMessages((ms) => ms.map((m) => (m.id === id && m.role === "assistant" ? f(m) : m)));
  }, []);

  const send = useCallback(async (question: string, language: Language = "auto") => {
    const q = question.trim();
    if (q.length < 3 || controller.current) return;
    lastRequest.current = { question: q, language };
    const ctrl = new AbortController();
    controller.current = ctrl;
    const assistantId = newId();
    setMessages((ms) => [
      ...ms,
      { id: newId(), role: "user", content: q },
      { id: assistantId, role: "assistant", question: q, content: "", sources: [], done: null,
        error: null, stopped: false, telemetry: { ...emptyTelemetry } },
    ]);
    setError(null);
    setStatus("loading");
    const t0 = performance.now();
    let firstToken: number | null = null;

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
            if (res.status === 422 && Array.isArray(body.detail)) {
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
            case "sources": {
              const e = data as SourcesEvent;
              const scores = e.sources.map((s) => s.rerank_score);
              patch(assistantId, (m) => ({
                ...m, sources: e.sources,
                telemetry: {
                  ...m.telemetry,
                  avgScore: scores.length ? scores.reduce((a, b) => a + b, 0) / scores.length : null,
                  bestScore: scores.length ? Math.max(...scores) : null,
                },
              }));
              setStatus("streaming");
              break;
            }
            case "token": {
              const e = data as TokenEvent;
              if (firstToken === null) {
                firstToken = performance.now();
                const ttft = firstToken - t0;
                patch(assistantId, (m) => ({ ...m, telemetry: { ...m.telemetry, clientTtftMs: ttft } }));
              }
              patch(assistantId, (m) => ({ ...m, content: m.content + e.content }));
              break;
            }
            case "done": {
              const e = data as DoneEvent;
              const total = performance.now() - t0;
              patch(assistantId, (m) => ({
                ...m, content: e.answer, done: e,
                telemetry: { ...m.telemetry, server: e.latency, clientTotalMs: total },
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
      if (ctrl.signal.aborted) {
        patch(assistantId, (m) => ({ ...m, stopped: true }));
        setStatus("idle");
      } else if (msg === "__closed__") {
        setStatus("idle");
      } else {
        patch(assistantId, (m) => ({ ...m, error: msg }));
        setError(msg);
        setStatus("error");
      }
    } finally {
      controller.current = null;
    }
    // fetchEventSource resolves (does not throw) when the signal is aborted: Stop lands here
    if (ctrl.signal.aborted) patch(assistantId, (m) => ({ ...m, stopped: true }));
    setStatus((s) => (s === "loading" || s === "streaming" ? "idle" : s));
  }, [patch, sessionId]);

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

  return { messages, status, error, sessionId, send, stop, retry, reset, dismissError };
}
