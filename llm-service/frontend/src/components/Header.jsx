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

export default function Header({ status, onRefresh, activePage, onPageChange }) {
  const style = STATUS_STYLES[status] || STATUS_STYLES.offline;

  return (
    <header className="border-b border-slate-200 bg-white/95 backdrop-blur">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-4 py-4">
        <div className="flex flex-wrap items-center gap-6">
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            LLM Control Center
          </h1>

          <nav className="flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-100 p-1">
            <button
              type="button"
              onClick={() => onPageChange?.("gateway")}
              className={`rounded-md px-3 py-1.5 text-xs font-medium transition ${
                activePage === "gateway"
                  ? "bg-white text-slate-900 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Gateway Playground
            </button>
            <button
              type="button"
              onClick={() => onPageChange?.("document-qa")}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                activePage === "document-qa"
                  ? "bg-white text-slate-900 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <svg
                className="h-3.5 w-3.5"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <circle cx="11" cy="11" r="8" />
                <path d="m21 21-4.3-4.3" />
              </svg>
              Module VI Document Q&amp;A
            </button>
          </nav>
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
