const API_BASE_URL = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");

export function getApiBaseUrl() {
  return API_BASE_URL;
}

function extractErrorMessage(data, statusCode) {
  if (!data) return `HTTP ${statusCode}`;
  if (typeof data.detail === "string") return data.detail;
  if (data.detail?.message && data.detail?.error) {
    return `${data.detail.message}: ${data.detail.error}`;
  }
  return data.detail?.message || data.detail?.error || `HTTP ${statusCode}`;
}

export async function fetchHealth(signal) {
  const response = await fetch(`${API_BASE_URL}/health`, { signal });
  if (!response.ok) {
    throw new Error(`Health check failed with HTTP ${response.status}`);
  }
  return response.json();
}

export async function streamChat(
  { message, systemPrompt },
  { onStart, onToken, onDone, onError, signal } = {}
) {
  const payload = { message };
  if (systemPrompt && systemPrompt.trim()) {
    payload.system_prompt = systemPrompt.trim();
  }

  const response = await fetch(`${API_BASE_URL}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });

  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(extractErrorMessage(data, response.status));
  }

  const reader = response.body?.getReader();
  if (!reader) {
    throw new Error("Streaming response body is not readable in this browser.");
  }

  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const blocks = buffer.split(/\r?\n\r?\n/);
    buffer = blocks.pop() || "";

    for (const block of blocks) {
      for (const rawLine of block.split(/\r?\n/)) {
        const line = rawLine.trim();
        if (!line.startsWith("data:")) continue;

        const rawData = line.slice(5).trim();
        if (!rawData || rawData === "[DONE]") continue;

        let parsed;
        try {
          parsed = JSON.parse(rawData);
        } catch {
          continue;
        }

        if (parsed.type === "start") {
          onStart?.(parsed);
        } else if (parsed.type === "token") {
          onToken?.(parsed.token || "");
        } else if (parsed.type === "done") {
          onDone?.(parsed);
        } else if (parsed.type === "error") {
          onError?.(parsed.message || parsed.error || "Stream error occurred.");
        }
      }
    }
  }
}

export async function sendChatOnce({ message, systemPrompt, signal }) {
  let fullText = "";
  let startMeta = {};
  let doneMeta = {};
  let streamError = "";

  await streamChat(
    { message, systemPrompt },
    {
      signal,
      onStart: (data) => {
        startMeta = data;
      },
      onToken: (token) => {
        fullText += token;
      },
      onDone: (data) => {
        doneMeta = data;
      },
      onError: (msg) => {
        streamError = msg;
      },
    }
  );

  if (streamError && !fullText) {
    throw new Error(streamError);
  }

  const failedProviders = Array.isArray(doneMeta.failed_providers)
    ? doneMeta.failed_providers
    : [];

  return {
    response: fullText,
    provider: doneMeta.provider || startMeta.provider || null,
    model: doneMeta.model || null,
    cached: Boolean(doneMeta.cache_hit ?? startMeta.cache_hit),
    fallback_used: failedProviders.length > 0,
    failed_providers: failedProviders,
    response_time_ms:
      typeof doneMeta.response_time === "number"
        ? Math.round(doneMeta.response_time * 1000)
        : null,
  };
}

export async function extractStructuredData(text) {
  const response = await fetch(`${API_BASE_URL}/extract`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });

  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(extractErrorMessage(data, response.status));
  }
  return data;
}

export async function askDocument({ question }) {
  const response = await fetch(`${API_BASE_URL}/rag/answer`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });

  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(extractErrorMessage(data, response.status));
  }

  return {
    status: data.status || "success",
    answer: data.answer || "",
    sources: Array.isArray(data.sources) ? data.sources : [],
    provider: data.provider || null,
    model: data.model || null,
    retrieved_chunks: data.retrieved_chunks ?? 0,
    reranked_chunks: data.reranked_chunks ?? 0,
    total_execution_time: data.total_execution_time ?? null,
  };
}
