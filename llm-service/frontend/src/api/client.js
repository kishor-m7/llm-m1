const API_BASE_URL = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");

export function getApiBaseUrl() {
  return API_BASE_URL;
}

export async function fetchHealth(signal) {
  const response = await fetch(`${API_BASE_URL}/health`, { signal });
  if (!response.ok) {
    throw new Error(`Health check failed with HTTP ${response.status}`);
  }
  return response.json();
}

export async function fetchModels(signal) {
  const response = await fetch(`${API_BASE_URL}/models`, { signal });
  if (!response.ok) {
    throw new Error(`Failed to fetch models (HTTP ${response.status})`);
  }
  return response.json();
}

export async function sendChatOnce({ message, systemPrompt, temperature = 0.7 }) {
  const response = await fetch(`${API_BASE_URL}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      message,
      stream: false,
      system_prompt: systemPrompt || undefined,
      temperature,
    }),
  });

  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof data.detail === "string" ? data.detail : data.detail?.error || `HTTP ${response.status}`;
    throw new Error(detail);
  }
  return data;
}

export async function streamChat(
  { message, systemPrompt, temperature = 0.7 },
  { onMetadata, onChunk, onDone, onError, signal }
) {
  const response = await fetch(`${API_BASE_URL}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      message,
      stream: true,
      system_prompt: systemPrompt || undefined,
      temperature,
    }),
    signal,
  });

  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    const detail = typeof data.detail === "string" ? data.detail : data.detail?.error || `HTTP ${response.status}`;
    throw new Error(detail);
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
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() || "";

    for (const block of blocks) {
      let eventType = "message";
      let rawData = "";

      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) {
          eventType = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          rawData += line.slice(5).trim();
        }
      }

      if (!rawData) continue;

      let parsed;
      try {
        parsed = JSON.parse(rawData);
      } catch {
        continue;
      }

      if (eventType === "metadata") onMetadata?.(parsed);
      else if (eventType === "chunk") onChunk?.(parsed.content || "");
      else if (eventType === "done") onDone?.(parsed);
      else if (eventType === "error") onError?.(parsed.error || "Stream error occurred.");
    }
  }
}

export async function extractStructuredData(text) {
  const response = await fetch(`${API_BASE_URL}/extract`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });

  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof data.detail === "string" ? data.detail : data.detail?.error || `HTTP ${response.status}`;
    throw new Error(detail);
  }
  return data;
}

export async function askDocument({ question, history = [] }) {
  const response = await fetch(`${API_BASE_URL}/answer`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, history }),
  });

  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof data.detail === "string" ? data.detail : data.detail?.error || `HTTP ${response.status}`;
    throw new Error(detail);
  }

  return {
    answer: data.answer,
    found: Boolean(data.found),
    citations: Array.isArray(data.citations) ? data.citations : [],
  };
}
