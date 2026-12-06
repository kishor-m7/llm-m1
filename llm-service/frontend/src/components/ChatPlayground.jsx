import React, { useRef, useState } from "react";
import { sendChatOnce, streamChat } from "../api/client";

export default function ChatPlayground({ onMetaUpdate }) {
  const [message, setMessage] = useState("");
  const [streamMode, setStreamMode] = useState(true);
  const [loading, setLoading] = useState(false);
  const [responseText, setResponseText] = useState("");
  const [meta, setMeta] = useState(null);
  const [error, setError] = useState("");
  const abortRef = useRef(null);

  async function handleSubmit(event) {
    event.preventDefault();
    const trimmed = message.trim();
    if (!trimmed) return;

    setLoading(true);
    setError("");
    setResponseText("");
    setMeta(null);

    const startedAt = performance.now();

    try {
      if (!streamMode) {
        const result = await sendChatOnce({ message: trimmed });
        setResponseText(result.response);
        const updatedMeta = {
          provider: result.provider,
          model: result.model,
          fallbackUsed: result.fallback_used,
          cached: result.cached,
          latencyMs: result.latency_ms,
        };
        setMeta(updatedMeta);
        onMetaUpdate?.(updatedMeta);
      } else {
        abortRef.current = new AbortController();
        let currentMeta = {};

        await streamChat(
          { message: trimmed },
          {
            signal: abortRef.current.signal,
            onMetadata: (data) => {
              currentMeta = {
                provider: data.provider,
                model: data.model,
                fallbackUsed: data.fallback_used,
                cached: data.cached,
                latencyMs: null,
              };
              setMeta(currentMeta);
              onMetaUpdate?.(currentMeta);
            },
            onChunk: (chunk) => {
              setResponseText((prev) => prev + chunk);
            },
            onDone: (data) => {
              const finalMeta = {
                provider: data.provider || currentMeta.provider,
                model: data.model || currentMeta.model,
                fallbackUsed: data.fallback_used ?? currentMeta.fallbackUsed,
                cached: data.cached ?? currentMeta.cached,
                latencyMs: data.latency_ms ?? Math.round(performance.now() - startedAt),
              };
              setMeta(finalMeta);
              onMetaUpdate?.(finalMeta);
            },
            onError: (msg) => {
              setError(msg);
            },
          }
        );
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        setError(err.message || "Request failed.");
      }
    } finally {
      setLoading(false);
      abortRef.current = null;
    }
  }

  function handleStop() {
    abortRef.current?.abort();
  }

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold text-slate-900">Chat Playground</h2>
          <p className="text-xs text-slate-600">
            Routes through Gemini &rarr; Groq &rarr; NVIDIA with live SSE streaming and TTL caching.
          </p>
        </div>

        <label className="inline-flex cursor-pointer items-center gap-2 text-xs font-medium text-slate-700">
          <input
            type="checkbox"
            checked={streamMode}
            onChange={(e) => setStreamMode(e.target.checked)}
            className="h-4 w-4 rounded border-slate-300 bg-white text-indigo-600 focus:ring-indigo-500"
          />
          Stream (SSE)
        </label>
      </div>

      <form onSubmit={handleSubmit} className="mt-4 space-y-3">
        <textarea
          rows={3}
          value={message}
          onChange={(e) => setMessage(e.target.value)}
          placeholder="Ask any question..."
          className="w-full rounded-lg border border-slate-300 bg-white p-3 text-sm text-slate-900 placeholder-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
        />

        <div className="flex items-center gap-2">
          <button
            type="submit"
            disabled={loading || !message.trim()}
            className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white shadow-sm transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? "Generating..." : "Send Prompt"}
          </button>

          {loading && streamMode && (
            <button
              type="button"
              onClick={handleStop}
              className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
            >
              Stop
            </button>
          )}
        </div>
      </form>

      {meta && (
        <div className="mt-4 flex flex-wrap gap-2 text-xs">
          <span className="rounded-md border border-slate-200 bg-slate-100 px-2.5 py-1 text-slate-700">
            Provider: <strong className="capitalize text-indigo-700">{meta.provider}</strong>
          </span>
          <span className="rounded-md border border-slate-200 bg-slate-100 px-2.5 py-1 font-mono text-slate-700">
            {meta.model}
          </span>
          <span
            className={`rounded-md border px-2.5 py-1 font-medium ${
              meta.fallbackUsed
                ? "border-amber-200 bg-amber-50 text-amber-800"
                : "border-emerald-200 bg-emerald-50 text-emerald-800"
            }`}
          >
            {meta.fallbackUsed ? "Fallback Triggered" : "Primary Provider"}
          </span>
          <span className="rounded-md border border-slate-200 bg-slate-100 px-2.5 py-1 text-slate-700">
            Cache: <strong>{meta.cached ? "HIT" : "MISS"}</strong>
          </span>
          {meta.latencyMs !== null && (
            <span className="rounded-md border border-slate-200 bg-slate-100 px-2.5 py-1 text-slate-700">
              Latency: <strong>{meta.latencyMs} ms</strong>
            </span>
          )}
        </div>
      )}

      {error && (
        <div className="mt-4 rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800">
          {error}
        </div>
      )}

      <div className="mt-4 min-h-[140px] whitespace-pre-wrap rounded-lg border border-slate-200 bg-slate-50 p-4 text-sm leading-relaxed text-slate-900">
        {responseText || (
          <span className="text-slate-500">
            Response tokens will appear here in real time.
          </span>
        )}
      </div>
    </div>
  );
}
