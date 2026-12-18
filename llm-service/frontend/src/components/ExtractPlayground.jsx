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
        fallbackUsed: false,
        cached: Boolean(data.cache_hit),
        latencyMs:
          typeof data.total_execution_time === "number"
            ? Math.round(data.total_execution_time * 1000)
            : null,
      });
    } catch (err) {
      setError(err.message || "Extraction failed.");
      setResult(null);
    } finally {
      setLoading(false);
    }
  }

  const payments = Array.isArray(result?.data?.payments) ? result.data.payments : [];

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold text-slate-900">Payment Extraction</h2>
          <p className="text-xs text-slate-600">
            Extracts structured payment entries (name, amount, currency, date) from unstructured text via{" "}
            <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-slate-800">POST /extract</code>.
          </p>
        </div>
      </div>

      <form onSubmit={handleExtract} className="mt-4 space-y-3">
        <textarea
          rows={3}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="e.g., Rahul paid 500 rupees yesterday and Priya sent ₹1,50,000 on 2026-12-03."
          className="w-full rounded-lg border border-slate-300 bg-white p-3 text-sm text-slate-900 placeholder-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
        />

        <button
          type="submit"
          disabled={loading || !text.trim()}
          className="rounded-lg bg-emerald-600 px-4 py-2 text-sm font-medium text-white shadow-sm transition hover:bg-emerald-700 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {loading ? "Extracting..." : "Extract Payments"}
        </button>
      </form>

      {error && (
        <div className="mt-4 rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800">
          {error}
        </div>
      )}

      {result && (
        <div className="mt-4 space-y-3">
          <div className="flex flex-wrap gap-2 text-xs">
            {result.provider && (
              <span className="rounded-md border border-slate-200 bg-slate-100 px-2.5 py-1 text-slate-700">
                Provider: <strong className="text-emerald-700">{result.provider}</strong>
              </span>
            )}
            {result.model && (
              <span className="rounded-md border border-slate-200 bg-slate-100 px-2.5 py-1 font-mono text-slate-700">
                {result.model}
              </span>
            )}
            <span className="rounded-md border border-slate-200 bg-slate-100 px-2.5 py-1 text-slate-700">
              Cache: <strong>{result.cache_hit ? "HIT" : "MISS"}</strong>
            </span>
            {typeof result.total_execution_time === "number" && (
              <span className="rounded-md border border-slate-200 bg-slate-100 px-2.5 py-1 text-slate-700">
                Time: <strong>{Math.round(result.total_execution_time * 1000)} ms</strong>
              </span>
            )}
          </div>

          {payments.length === 0 ? (
            <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-800">
              No payment entries were detected in the text.
            </div>
          ) : (
            <div className="space-y-2">
              {payments.map((payment, idx) => (
                <div
                  key={`${payment.name || "payment"}-${idx}`}
                  className="grid grid-cols-2 gap-2 sm:grid-cols-4"
                >
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
                    <div className="text-[11px] font-medium uppercase tracking-wider text-slate-600">
                      Name
                    </div>
                    <div className="mt-0.5 text-sm font-medium text-slate-900">
                      {payment.name ?? "null"}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
                    <div className="text-[11px] font-medium uppercase tracking-wider text-slate-600">
                      Amount
                    </div>
                    <div className="mt-0.5 text-sm font-medium text-slate-900">
                      {payment.amount ?? "null"}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
                    <div className="text-[11px] font-medium uppercase tracking-wider text-slate-600">
                      Currency
                    </div>
                    <div className="mt-0.5 text-sm font-medium text-slate-900">
                      {payment.currency ?? "null"}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
                    <div className="text-[11px] font-medium uppercase tracking-wider text-slate-600">
                      Date
                    </div>
                    <div className="mt-0.5 text-sm font-medium text-slate-900">
                      {payment.date ?? "null"}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}

          <pre className="overflow-x-auto rounded-lg border border-slate-200 bg-slate-50 p-3 font-mono text-xs text-emerald-900">
            {JSON.stringify(
              {
                status: result.status,
                provider: result.provider,
                model: result.model,
                data: result.data,
                cache_hit: result.cache_hit,
                total_execution_time: result.total_execution_time,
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
