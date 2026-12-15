import React, { useState } from "react";
import { askDocument } from "../api/client";

export default function DocumentQA() {
  const [question, setQuestion] = useState("");
  const [history, setHistory] = useState([]);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [citationsOpen, setCitationsOpen] = useState(true);

  async function handleSubmit(event) {
    event.preventDefault();
    const trimmed = question.trim();
    if (!trimmed) return;

    setLoading(true);
    setError("");

    try {
      const response = await askDocument({ question: trimmed, history });
      setResult(response);
      setHistory((prev) => [
        ...prev,
        { role: "user", content: trimmed },
        { role: "assistant", content: response.answer || "" },
      ]);
      setQuestion("");
    } catch (err) {
      setError(err.message || "Request failed.");
    } finally {
      setLoading(false);
    }
  }

  function handleClearHistory() {
    setHistory([]);
    setResult(null);
    setError("");
  }

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold text-slate-900">Document Q&amp;A</h2>
          <p className="text-xs text-slate-600">
            Ask grounded questions against indexed documents with conversation history and verified citations.
          </p>
        </div>

        {history.length > 0 && (
          <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-700">
            {history.length / 2} {history.length / 2 === 1 ? "turn" : "turns"} in history
          </span>
        )}
      </div>

      <form onSubmit={handleSubmit} className="mt-4 space-y-3">
        <textarea
          rows={3}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a question about your indexed document..."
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
            onClick={handleClearHistory}
            disabled={loading || (history.length === 0 && !result && !error)}
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Clear History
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
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">Answer</span>
            <span
              className={
                result.found
                  ? "inline-flex items-center rounded-full bg-emerald-100 px-2.5 py-0.5 text-xs font-medium text-emerald-800"
                  : "inline-flex items-center rounded-full bg-amber-100 px-2.5 py-0.5 text-xs font-medium text-amber-800"
              }
            >
              {result.found ? "Grounded" : "Not Found"}
            </span>
          </div>

          <p className="whitespace-pre-wrap text-sm leading-relaxed text-slate-900">{result.answer}</p>

          {result.citations && result.citations.length > 0 && (
            <div className="border-t border-slate-200 pt-3">
              <button
                type="button"
                onClick={() => setCitationsOpen((prev) => !prev)}
                className="flex w-full items-center justify-between text-left text-xs font-semibold text-slate-700 hover:text-slate-900"
              >
                <span>Verified Citations ({result.citations.length})</span>
                <span>{citationsOpen ? "Hide" : "Show"}</span>
              </button>

              {citationsOpen && (
                <ul className="mt-2 space-y-2">
                  {result.citations.map((citation, idx) => (
                    <li
                      key={`${citation.source || "src"}-${citation.page ?? idx}-${idx}`}
                      className="rounded-md border border-slate-200 bg-white p-2.5 text-xs text-slate-700"
                    >
                      <div className="flex flex-wrap items-center gap-2 font-medium text-slate-900">
                        <span>{citation.source || "Document"}</span>
                        {citation.page !== undefined && citation.page !== null && (
                          <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[11px] text-slate-600">
                            p.{citation.page}
                          </span>
                        )}
                      </div>
                      {citation.quote && (
                        <p className="mt-1 italic text-slate-600">&ldquo;{citation.quote}&rdquo;</p>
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
