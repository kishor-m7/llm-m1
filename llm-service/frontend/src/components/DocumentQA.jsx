import React, { useState } from "react";
import { askDocument } from "../api/client";

export default function DocumentQA() {
  const [question, setQuestion] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [sourcesOpen, setSourcesOpen] = useState(true);

  async function handleSubmit(event) {
    event.preventDefault();
    const trimmed = question.trim();
    if (!trimmed) return;

    setLoading(true);
    setError("");

    try {
      const response = await askDocument({ question: trimmed });
      setResult(response);
    } catch (err) {
      setError(err.message || "Request failed.");
      setResult(null);
    } finally {
      setLoading(false);
    }
  }

  function handleClear() {
    setQuestion("");
    setResult(null);
    setError("");
  }

  const hasSources = Boolean(result?.sources && result.sources.length > 0);
  const isGrounded = result?.status === "success" && hasSources;

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Module VI: Deep Learning Models Q&amp;A
          </h2>
          <p className="text-xs text-slate-600">
            Ask grounded questions against the indexed Module VI PDF using hybrid ChromaDB + BM25 retrieval and CrossEncoder reranking via{" "}
            <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-slate-800">POST /rag/answer</code>.
          </p>
        </div>
      </div>

      <form onSubmit={handleSubmit} className="mt-4 space-y-3">
        <textarea
          rows={3}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="e.g., What does BERT stand for? or What are the three gates in an LSTM?"
          className="w-full rounded-lg border border-slate-300 bg-white p-3 text-sm text-slate-900 placeholder-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
        />

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="submit"
            disabled={loading || !question.trim()}
            className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? "Asking..." : "Ask"}
          </button>

          <button
            type="button"
            onClick={handleClear}
            disabled={loading || (!question && !result && !error)}
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Clear
          </button>
        </div>
      </form>

      {error && (
        <div className="mt-4 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
          {error}
        </div>
      )}

      {result && (
        <div className="mt-4 space-y-3 rounded-lg border border-slate-200 bg-slate-50 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Answer
            </span>

            <div className="flex flex-wrap items-center gap-2">
              {result.provider && (
                <span className="rounded-md border border-slate-200 bg-white px-2 py-0.5 text-[11px] text-slate-700">
                  {result.provider}
                  {result.model ? ` · ${result.model}` : ""}
                </span>
              )}
              {typeof result.total_execution_time === "number" && (
                <span className="rounded-md border border-slate-200 bg-white px-2 py-0.5 text-[11px] text-slate-600">
                  {Math.round(result.total_execution_time * 1000)} ms
                </span>
              )}
              <span
                className={
                  isGrounded
                    ? "inline-flex items-center rounded-full bg-emerald-100 px-2.5 py-0.5 text-xs font-medium text-emerald-800"
                    : "inline-flex items-center rounded-full bg-amber-100 px-2.5 py-0.5 text-xs font-medium text-amber-800"
                }
              >
                {isGrounded ? "Grounded" : "Out of Scope / Uncited"}
              </span>
            </div>
          </div>

          <p className="whitespace-pre-wrap text-sm leading-relaxed text-slate-900">
            {result.answer}
          </p>

          {hasSources && (
            <div className="border-t border-slate-200 pt-3">
              <button
                type="button"
                onClick={() => setSourcesOpen((prev) => !prev)}
                className="flex w-full items-center justify-between text-left text-xs font-semibold text-slate-700 hover:text-slate-900"
              >
                <span>Verified Sources ({result.sources.length})</span>
                <span>{sourcesOpen ? "Hide" : "Show"}</span>
              </button>

              {sourcesOpen && (
                <ul className="mt-2 space-y-1.5">
                  {result.sources.map((src, idx) => (
                    <li
                      key={`${src.source || "src"}-${src.page_number ?? idx}-${idx}`}
                      className="flex flex-wrap items-center gap-2 rounded-md border border-slate-200 bg-white px-3 py-2 text-xs text-slate-700"
                    >
                      <span className="font-medium text-slate-900">
                        {src.source || "Document"}
                      </span>
                      {src.page_number !== undefined && src.page_number !== null && (
                        <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[11px] text-slate-600">
                          p.{src.page_number}
                        </span>
                      )}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
