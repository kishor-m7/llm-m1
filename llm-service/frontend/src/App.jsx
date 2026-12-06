import React, { useCallback, useEffect, useState } from "react";
import { fetchHealth, fetchModels } from "./api/client";
import ChatPlayground from "./components/ChatPlayground";
import ExtractPlayground from "./components/ExtractPlayground";
import Header from "./components/Header";
import ProviderStatusPanel from "./components/ProviderStatusPanel";

const DEFAULT_PROVIDERS = [
  { priority: 1, provider: "gemini", model: "gemini-2.5-flash", configured: false },
  { priority: 2, provider: "groq", model: "llama-3.3-70b-versatile", configured: false },
  { priority: 3, provider: "nvidia", model: "meta/llama-3.1-8b-instruct", configured: false },
];

export default function App() {
  const [apiStatus, setApiStatus] = useState("waking");
  const [providers, setProviders] = useState(DEFAULT_PROVIDERS);
  const [lastMeta, setLastMeta] = useState(null);

  const checkBackend = useCallback(async () => {
    setApiStatus("waking");
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 45000);

    try {
      await fetchHealth(controller.signal);
      const modelInfo = await fetchModels(controller.signal);
      if (Array.isArray(modelInfo.providers) && modelInfo.providers.length > 0) {
        setProviders(modelInfo.providers);
      }
      setApiStatus("online");
    } catch {
      setApiStatus("offline");
    } finally {
      clearTimeout(timer);
    }
  }, []);

  useEffect(() => {
    checkBackend();
  }, [checkBackend]);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <Header status={apiStatus} onRefresh={checkBackend} />

      <main className="mx-auto max-w-6xl space-y-6 px-4 py-6">
        <ProviderStatusPanel providers={providers} lastMeta={lastMeta} />

        <div className="grid gap-6 lg:grid-cols-2">
          <ChatPlayground onMetaUpdate={setLastMeta} />
          <ExtractPlayground onMetaUpdate={setLastMeta} />
        </div>
      </main>
    </div>
  );
}
