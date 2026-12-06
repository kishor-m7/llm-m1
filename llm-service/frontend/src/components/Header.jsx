import React from "react";

const STATUS_STYLES = {
  online: {
    dot: "bg-emerald-600",
    badge: "border-emerald-200 bg-emerald-50 text-emerald-800",
    label: "API Online",
  },
  waking: {
    dot: "bg-amber-500 animate-pulse",
    badge: "border-amber-200 bg-amber-50 text-amber-800",
    label: "Waking Up",
  },
  offline: {
    dot: "bg-rose-600",
    badge: "border-rose-200 bg-rose-50 text-rose-800",
    label: "API Offline",
  },
};

export default function Header({ status, onRefresh }) {
  const style = STATUS_STYLES[status] || STATUS_STYLES.offline;

  return (
    <header className="border-b border-slate-200 bg-white/95 backdrop-blur">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-4 py-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            LLM Control Center
          </h1>
        </div>

        <div className="flex items-center gap-3">
          <span
            className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium ${style.badge}`}
          >
            <span className={`h-2 w-2 rounded-full ${style.dot}`} />
            {style.label}
          </span>

          <button
            type="button"
            onClick={onRefresh}
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 shadow-sm transition hover:border-slate-400 hover:bg-slate-50"
          >
            Refresh Status
          </button>
        </div>
      </div>

      {status === "waking" && (
        <div className="border-t border-amber-200 bg-amber-50 px-4 py-2 text-center text-sm font-medium text-amber-900">
          Waking up the server, please wait... Render free instances may take 20–50 seconds on cold start.
        </div>
      )}
    </header>
  );
}
