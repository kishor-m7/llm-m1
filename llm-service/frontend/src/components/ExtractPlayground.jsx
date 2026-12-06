import React, { useState } from "react";
import { extractStructuredData } from "../api/client";

export default function ExtractPlayground({ onMetaUpdate }) {
  const [text, setText] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  async function handleExtract(event) {
    event.preventDefault();
    if (!text.trim()) return;

    setLoading(true);
    setError("");
    try {
      const data = await extractStructuredData(text.trim());
      setResult(data);
      onMetaUpdate?.({
        provider: data.provider,
        model: data.model,
        fallbackUsed: data.fallback_used,
        cached: data.cached,
        latencyMs: data.latency_ms,
      });
    } catch (err) {
      setError(err.message || "Extraction failed.");
      setResult(null);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold text-slate-900">Structured Extraction</h2>
          <p className="text-xs text-slate-600">
            Converts unstructured payment text into Pydantic-validated JSON via{" "}
            <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-slate-800">POST /extract</code>.
          </p>
        </div>
      </div>

      <form onSubmit={handleExtract} className="mt-4 space-y-3">
        <textarea
          rows={2}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="e.g., Rahul paid 500 rupees on 3 Dec."
          className="w-full rounded-lg border border-slate-300 bg-white p-3 text-sm text-slate-900 placeholder-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
        />

        <button
          type="submit"
          disabled={loading || !text.trim()}
          className="rounded-lg bg-emerald-600 px-4 py-2 text-sm font-medium text-white shadow-sm transition hover:bg-emerald-700 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {loading ? "Extracting..." : "Extract JSON"}
        </button>
      </form>

      {error && (
        <div className="mt-4 rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800">
          {error}
        </div>
      )}

      {result && (
        <div className="mt-4 space-y-3">
          <div className="grid grid-cols-3 gap-3">
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
              <div className="text-[11px] font-medium uppercase tracking-wider text-slate-600">Name</div>
              <div className="mt-1 font-medium text-slate-900">{result.name ?? "null"}</div>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
              <div className="text-[11px] font-medium uppercase tracking-wider text-slate-600">Amount</div>
              <div className="mt-1 font-medium text-slate-900">{result.amount ?? "null"}</div>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
              <div className="text-[11px] font-medium uppercase tracking-wider text-slate-600">Date</div>
              <div className="mt-1 font-medium text-slate-900">{result.date ?? "null"}</div>
            </div>
          </div>

          <pre className="overflow-x-auto rounded-lg border border-slate-200 bg-slate-50 p-3 font-mono text-xs text-emerald-900">
            {JSON.stringify(
              {
                name: result.name,
                amount: result.amount,
                date: result.date,
                provider: result.provider,
                latency_ms: result.latency_ms,
                cached: result.cached,
                missing_fields: result.missing_fields,
              },
              null,
              2
            )}
          </pre>
        </div>
      )}
    </div>
  );
}
