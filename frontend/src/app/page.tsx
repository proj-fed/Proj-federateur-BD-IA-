"use client";

import { useCallback, useEffect, useMemo, useState } from "react";

import { ChatWindow } from "@/components/ChatWindow";
import { Composer } from "@/components/Composer";
import { ErrorToast } from "@/components/ErrorToast";
import { SourceDrawer } from "@/components/SourceDrawer";
import { TelemetryBar } from "@/components/TelemetryBar";
import { useChatStream } from "@/hooks/useChatStream";
import { fetchHealth } from "@/lib/api";
import type { AssistantMessage, Health } from "@/lib/types";

export default function Home() {
  const chat = useChatStream();
  const [drawer, setDrawer] = useState<{ messageId: string; index: number } | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState(false);

  useEffect(() => {
    const ctrl = new AbortController();
    const load = () => fetchHealth(ctrl.signal).then((h) => { setHealth(h); setHealthError(false); })
      .catch(() => { if (!ctrl.signal.aborted) setHealthError(true); });
    load();
    const t = setInterval(load, 30_000);
    return () => { ctrl.abort(); clearInterval(t); };
  }, []);

  const drawerMessage = useMemo(
    () => chat.messages.find((m): m is AssistantMessage => m.role === "assistant" && m.id === drawer?.messageId) ?? null,
    [chat.messages, drawer],
  );
  const lastAssistant = useMemo(
    () => [...chat.messages].reverse().find((m): m is AssistantMessage => m.role === "assistant") ?? null,
    [chat.messages],
  );
  const closeDrawer = useCallback(() => setDrawer(null), []);

  return (
    <div className="flex h-dvh flex-col bg-slate-100 dark:bg-slate-950">
      <header className="flex items-center justify-between gap-3 border-b border-slate-200 bg-white px-4 py-3 dark:border-slate-800 dark:bg-slate-900">
        <div className="min-w-0">
          <h1 className="truncate text-base font-semibold text-slate-900 dark:text-slate-100">Vehicle Diagnostics &amp; Maintenance Assistant</h1>
          <p className="truncate text-xs text-slate-500">Ford F-150 2017 · owner&apos;s manuals EN/FR · OBD-II codes</p>
        </div>
        <div className="flex items-center gap-3">
          <HealthDots health={health} unreachable={healthError} />
          <button
            onClick={() => { chat.reset(); setDrawer(null); }}
            className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
          >
            New chat
          </button>
        </div>
      </header>

      <main className="flex min-h-0 flex-1 flex-col overflow-y-auto">
        <ChatWindow
          messages={chat.messages}
          status={chat.status}
          onCite={(m, index) => setDrawer({ messageId: m.id, index })}
          onExample={(q) => chat.send(q)}
          onRate={(m, rating) => { if (m.done?.query_id) void chat.rate(m.id, m.done.query_id, rating); }}
        />
      </main>

      <div className="border-t border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
        <TelemetryBar status={chat.status} telemetry={lastAssistant?.telemetry ?? null} />
        <div className="mx-auto max-w-3xl">
          <Composer status={chat.status} onSend={chat.send} onStop={chat.stop} />
        </div>
      </div>

      <SourceDrawer
        question={drawerMessage?.question ?? ""}
        sources={drawerMessage?.sources ?? []}
        citedIds={drawerMessage?.done?.cited_chunk_ids ?? []}
        active={drawerMessage ? drawer!.index : null}
        onSelect={(index) => setDrawer((d) => (d ? { ...d, index } : d))}
        onClose={closeDrawer}
      />
      <ErrorToast message={chat.error} onRetry={chat.retry} onDismiss={chat.dismissError} />
    </div>
  );
}

function HealthDots({ health, unreachable }: { health: Health | null; unreachable: boolean }) {
  if (unreachable) return <span className="text-xs text-red-600">API unreachable</span>;
  if (!health) return null;
  const items: [string, string][] = [["Qdrant", health.qdrant], ["Postgres", health.postgres], ["LLM", health.ollama]];
  return (
    <span className="hidden items-center gap-3 text-xs text-slate-500 sm:flex">
      {items.map(([name, v]) => (
        <span key={name} className="flex items-center gap-1" title={v}>
          <span className={`h-2 w-2 rounded-full ${v.startsWith("ok") ? "bg-emerald-500" : "bg-red-500"}`} />
          {name}
        </span>
      ))}
    </span>
  );
}
