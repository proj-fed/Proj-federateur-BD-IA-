"use client";

interface Props {
  message: string | null;
  onRetry: () => void;
  onDismiss: () => void;
}

export function ErrorToast({ message, onRetry, onDismiss }: Props) {
  return (
    <div
      role="alert"
      className={`pointer-events-none fixed inset-x-0 bottom-28 z-50 flex justify-center px-4 transition-all duration-300 ${message ? "translate-y-0 opacity-100" : "translate-y-4 opacity-0"}`}
    >
      {message && (
        <div className="pointer-events-auto flex max-w-lg items-center gap-3 rounded-xl border border-red-200 bg-white px-4 py-3 text-sm shadow-lg dark:border-red-900 dark:bg-slate-900">
          <span className="text-red-600">⚠</span>
          <span className="flex-1 text-slate-700 dark:text-slate-200">{message}</span>
          <button onClick={onRetry} className="rounded-lg bg-red-600 px-3 py-1.5 font-medium text-white hover:bg-red-500">Retry</button>
          <button onClick={onDismiss} className="px-1 text-slate-400 hover:text-slate-600" aria-label="Dismiss">✕</button>
        </div>
      )}
    </div>
  );
}
