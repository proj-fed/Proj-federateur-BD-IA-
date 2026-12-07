"use client";

import { useState } from "react";

import type { ChatStatus, Language } from "@/lib/types";

interface Props {
  status: ChatStatus;
  onSend: (question: string, language: Language) => void;
  onStop: () => void;
}

export function Composer({ status, onSend, onStop }: Props) {
  const [text, setText] = useState("");
  const [language, setLanguage] = useState<Language>("auto");
  const busy = status === "loading" || status === "streaming";
  const valid = text.trim().length >= 3 && text.length <= 1000;

  const submit = () => {
    if (!valid || busy) return;
    onSend(text, language);
    setText("");
  };

  return (
    <form
      className="flex items-end gap-2 p-3 sm:p-4"
      onSubmit={(e) => { e.preventDefault(); submit(); }}
    >
      <select
        value={language}
        onChange={(e) => setLanguage(e.target.value as Language)}
        className="h-11 rounded-xl border border-slate-300 bg-white px-2 text-sm dark:border-slate-700 dark:bg-slate-900"
        aria-label="Answer language"
      >
        <option value="auto">Auto</option>
        <option value="en">EN</option>
        <option value="fr">FR</option>
      </select>
      <textarea
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(); }
        }}
        rows={1}
        maxLength={1000}
        placeholder="Ask about a warning light, an OBD-II code, a maintenance interval… / Posez votre question…"
        className="max-h-40 min-h-11 flex-1 resize-y rounded-xl border border-slate-300 bg-white px-3 py-2.5 text-sm shadow-sm outline-none transition focus:border-sky-500 focus:ring-2 focus:ring-sky-500/30 dark:border-slate-700 dark:bg-slate-900"
        aria-label="Question"
      />
      {busy ? (
        <button
          type="button"
          onClick={onStop}
          className="h-11 rounded-xl bg-slate-800 px-4 text-sm font-medium text-white transition hover:bg-slate-700 dark:bg-slate-200 dark:text-slate-900"
        >
          ■ Stop
        </button>
      ) : (
        <button
          type="submit"
          disabled={!valid}
          className="h-11 rounded-xl bg-sky-600 px-4 text-sm font-medium text-white transition hover:bg-sky-500 disabled:cursor-not-allowed disabled:opacity-40"
        >
          Send
        </button>
      )}
    </form>
  );
}
