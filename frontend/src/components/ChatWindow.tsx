"use client";

import { useEffect, useRef } from "react";

import { AnswerMarkdown } from "@/components/AnswerMarkdown";
import { pct, relevanceLevel } from "@/lib/api";
import type { AssistantMessage, ChatStatus, Message, Stage } from "@/lib/types";

interface Props {
  messages: Message[];
  status: ChatStatus;
  onCite: (message: AssistantMessage, index: number) => void;
  onExample: (q: string) => void;
  onRate: (message: AssistantMessage, rating: 1 | -1) => void;
}

const EXAMPLES = [
  "What does diagnostic code P0420 mean?",
  "How often should I replace the engine air filter?",
  "Comment vérifier le niveau d'huile moteur ?",
  "My battery warning light is on, what should I do?",
];

const STAGE_LABEL: Record<Stage, string> = {
  guardrail: "Checking the question…",
  cache: "Looking for a recent identical answer…",
  retrieval: "Searching the manuals (dense + BM25)…",
  rerank: "Reranking the passages…",
  generation: "Generating the answer…",
};

export function ChatWindow({ messages, status, onCite, onExample, onRate }: Props) {
  const end = useRef<HTMLDivElement>(null);
  const last = messages[messages.length - 1];
  const lastLen = last && last.role === "assistant" ? last.content.length : 0;

  useEffect(() => {
    end.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages.length, lastLen]);

  if (messages.length === 0) {
    return (
      <div className="mx-auto flex max-w-2xl flex-1 flex-col items-center justify-center px-6 text-center">
        <h2 className="text-2xl font-semibold text-slate-900 dark:text-slate-100">Ford F-150 2017 assistant</h2>
        <p className="mt-2 text-sm text-slate-500">
          Answers come only from the owner&apos;s manuals (EN/FR) and the OBD-II code list, with the page of every fact.
          When the documentation does not cover a question, the assistant says so.
        </p>
        <div className="mt-6 grid w-full gap-2 sm:grid-cols-2">
          {EXAMPLES.map((q) => (
            <button
              key={q}
              onClick={() => onExample(q)}
              className="rounded-xl border border-slate-200 bg-white px-4 py-3 text-left text-sm text-slate-700 transition hover:-translate-y-0.5 hover:border-sky-400 hover:shadow-sm dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300"
            >
              {q}
            </button>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto w-full max-w-3xl flex-1 space-y-6 px-4 py-6 sm:px-6">
      {messages.map((m, i) => {
        if (m.role === "user") {
          return (
            <div key={m.id} className="flex justify-end animate-fade-in">
              <p className="max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-sm bg-sky-600 px-4 py-2.5 text-sm text-white">{m.content}</p>
            </div>
          );
        }
        const isLast = i === messages.length - 1;
        const streaming = isLast && (status === "loading" || status === "streaming");
        const rel = m.telemetry.avgRelevance;
        const lowConfidence = m.done && !m.done.refused && rel != null && relevanceLevel(rel) === "low";
        return (
          <div key={m.id} className="animate-fade-in">
            <div className="rounded-2xl rounded-bl-sm border border-slate-200 bg-white px-4 py-3 text-sm shadow-sm dark:border-slate-800 dark:bg-slate-900">
              {m.content === "" && streaming && (
                <p className="flex items-center gap-2 text-slate-500" aria-live="polite">
                  <span className="typing-dots"><span /><span /><span /></span>
                  {m.stage ? STAGE_LABEL[m.stage] : "Sending…"}
                </p>
              )}
              {m.content !== "" && (
                <AnswerMarkdown text={m.content} sources={m.sources} streaming={streaming} onCite={(idx) => onCite(m, idx)} />
              )}
              {lowConfidence && (
                <p className="mt-2 rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-800 dark:bg-amber-900/30 dark:text-amber-200">
                  Low documentary confidence ({pct(rel!)}): check the cited passages before relying on this answer.
                </p>
              )}
              {m.stopped && <p className="mt-2 text-xs italic text-slate-400">Stopped.</p>}
              {m.error && <p className="mt-2 text-xs text-red-600">{m.error}</p>}
              {m.sources.length > 0 && (
                <div className="mt-3 flex flex-wrap items-center gap-1.5 border-t border-slate-100 pt-2 text-xs text-slate-500 dark:border-slate-800">
                  Sources:
                  {m.sources.map((s, idx) => (
                    <button
                      key={s.chunk_id}
                      onClick={() => onCite(m, idx)}
                      className="rounded-md border border-slate-200 px-1.5 py-0.5 transition hover:border-sky-400 hover:text-sky-700 dark:border-slate-700"
                      title={s.text.slice(0, 200)}
                    >
                      [{idx + 1}] {s.source.replace(/^2017-F-150-Owners-Manual-/, "Manual ").replace(/\.pdf$/, "")} {s.page ? `p.${s.page}` : s.chunk_id}
                    </button>
                  ))}
                </div>
              )}
              {m.done && (
                <div className="mt-2 flex flex-wrap items-center gap-3 text-xs text-slate-400">
                  {m.done.blocked && <span className="text-amber-600">Blocked by the input guardrail ({m.done.blocked}).</span>}
                  {m.done.refused && !m.done.blocked && <span className="text-amber-600">Not covered by the documentation: no answer was made up.</span>}
                  {m.done.cached && <span>From the answer cache (similarity {pct(m.done.cache_similarity ?? 1)})</span>}
                  {m.done.query_id && !m.done.blocked && (
                    <span className="ml-auto flex items-center gap-1">
                      Helpful?
                      {([1, -1] as const).map((r) => (
                        <button key={r} onClick={() => onRate(m, r)} disabled={m.feedback !== null}
                                aria-label={r === 1 ? "Helpful" : "Not helpful"}
                                className={`rounded-md px-1.5 py-0.5 transition hover:bg-slate-100 disabled:cursor-default dark:hover:bg-slate-800 ${m.feedback === r ? "bg-slate-100 dark:bg-slate-800" : ""} ${m.feedback !== null && m.feedback !== r ? "opacity-30" : ""}`}>
                          {r === 1 ? "👍" : "👎"}
                        </button>
                      ))}
                    </span>
                  )}
                </div>
              )}
            </div>
          </div>
        );
      })}
      <div ref={end} />
    </div>
  );
}
