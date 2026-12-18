import React, { useCallback, useEffect, useState } from "react";
import { fetchHealth } from "./api/client";
import ChatPlayground from "./components/ChatPlayground";
import DocumentQA from "./components/DocumentQA";
import ExtractPlayground from "./components/ExtractPlayground";
import Header from "./components/Header";
import ProviderStatusPanel from "./components/ProviderStatusPanel";

const PROVIDER_PRIORITY = ["Gemini", "Groq", "NVIDIA"];

function buildProvidersFromHealth(configuredProviders = []) {
  const configuredSet = new Set(
    configuredProviders.map((name) => String(name).trim().toLowerCase())
  );

  return PROVIDER_PRIORITY.map((name, index) => ({
    priority: index + 1,
    provider: name,
    configured: configuredSet.has(name.toLowerCase()),
  }));
}

export default function App() {
  const [apiStatus, setApiStatus] = useState("waking");
  const [providers, setProviders] = useState(() => buildProvidersFromHealth([]));
  const [lastMeta, setLastMeta] = useState(null);
  const [activePage, setActivePage] = useState(() =>
    window.location.hash === "#/document-qa" ? "document-qa" : "gateway"
  );

  const handlePageChange = useCallback((page) => {
    setActivePage(page);
    window.location.hash = page === "document-qa" ? "#/document-qa" : "#/gateway";
  }, []);

  useEffect(() => {
    const onHashChange = () => {
      setActivePage(window.location.hash === "#/document-qa" ? "document-qa" : "gateway");
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  const checkBackend = useCallback(async () => {
    setApiStatus("waking");
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 45000);

    try {
      const health = await fetchHealth(controller.signal);
      const configured = Array.isArray(health?.configured_providers)
        ? health.configured_providers
        : [];
      setProviders(buildProvidersFromHealth(configured));
      setApiStatus(health?.status === "healthy" ? "online" : "offline");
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
      <Header
        status={apiStatus}
        onRefresh={checkBackend}
        activePage={activePage}
        onPageChange={handlePageChange}
      />

      <main className="mx-auto max-w-6xl space-y-6 px-4 py-6">
        {activePage === "gateway" ? (
          <>
            <ProviderStatusPanel providers={providers} lastMeta={lastMeta} />

            <div className="grid gap-6 lg:grid-cols-2">
              <ChatPlayground onMetaUpdate={setLastMeta} />
              <ExtractPlayground onMetaUpdate={setLastMeta} />
            </div>
          </>
        ) : (
          <DocumentQA />
        )}
      </main>
    </div>
  );
}
