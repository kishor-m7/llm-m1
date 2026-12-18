import React from "react";

const ROLE_LABELS = {
  1: "Primary",
  2: "Fallback 1",
  3: "Fallback 2",
};

export default function ProviderStatusPanel({ providers, lastMeta }) {
  return (
    <section className="grid gap-3 md:grid-cols-3">
      {providers.map((item) => {
        const isActive =
          Boolean(lastMeta?.provider) &&
          lastMeta.provider.toLowerCase() === item.provider.toLowerCase();

        return (
          <div
            key={item.provider}
            className={`rounded-xl border bg-white p-4 shadow-sm transition ${
              isActive
                ? "border-indigo-400 ring-1 ring-indigo-200"
                : "border-slate-200"
            }`}
          >
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-600">
                {ROLE_LABELS[item.priority] || `Priority ${item.priority}`}
              </span>
              <span
                className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${
                  item.configured
                    ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                    : "border-slate-200 bg-slate-100 text-slate-700"
                }`}
              >
                {item.configured ? "Configured" : "Not Configured"}
              </span>
            </div>

            <div className="mt-2 flex items-baseline justify-between gap-2">
              <h2 className="text-base font-semibold text-slate-900">{item.provider}</h2>
              {isActive && (
                <span className="rounded border border-indigo-200 bg-indigo-50 px-2 py-0.5 text-[11px] font-medium text-indigo-700">
                  Last Used
                </span>
              )}
            </div>

            <p
              className="mt-1 truncate font-mono text-xs text-slate-600"
              title={isActive && lastMeta?.model ? lastMeta.model : undefined}
            >
              {isActive && lastMeta?.model
                ? lastMeta.model
                : item.configured
                ? "Configured via backend .env"
                : "API key / config missing"}
            </p>
          </div>
        );
      })}
    </section>
  );
}
