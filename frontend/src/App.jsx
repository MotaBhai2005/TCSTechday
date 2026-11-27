import { useCallback, useEffect, useState } from "react";
import ChatArea from "./components/ChatArea.jsx";
import { KeysModal, TextIngestModal } from "./components/Modals.jsx";
import Sidebar from "./components/Sidebar.jsx";

export default function App() {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [keysModalOpen, setKeysModalOpen] = useState(false);
  const [textModalOpen, setTextModalOpen] = useState(false);

  const [health, setHealth] = useState({
    keys_configured: false,
    key_count: 0,
    key_previews: [],
  });
  const [documents, setDocuments] = useState([]);
  const [stats, setStats] = useState({ document_count: 0, chunk_count: 0 });
  const [toasts, setToasts] = useState([]);

  const [config, setConfig] = useState({
    model: "gemini-3.8-flash",
    customModel: "gemini-3.1-flash-lite",
    embeddingModel: "gemini-embedding-001",
    topK: 5,
    temperature: 0.2,
    chunkSize: 900,
    chunkOverlap: 150,
    systemPrompt: "",
  });

  const [messages, setMessages] = useState([]);
  const [streaming, setStreaming] = useState(false);

  const showToast = useCallback((message, type = "info") => {
    const id = `${Date.now()}-${Math.random()}`;
    setToasts((prev) => [...prev, { id, message, type }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 4000);
  }, []);

  const refreshAll = useCallback(async () => {
    try {
      const [healthRes, docsRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/documents"),
      ]);
      const healthData = await healthRes.json();
      const docsData = await docsRes.json();

      setHealth(healthData);
      setDocuments(docsData.documents || []);
      setStats(docsData.stats || { document_count: 0, chunk_count: 0 });

      if (healthData.defaults) {
        setConfig((prev) => ({
          ...prev,
          systemPrompt: prev.systemPrompt || healthData.defaults.system_prompt || "",
          model: prev.model || healthData.defaults.generation_model,
        }));
      }
    } catch (err) {
      showToast(`Failed to connect to backend: ${err.message}`, "error");
    }
  }, [showToast]);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  const updateConfig = (patch) => {
    setConfig((prev) => ({ ...prev, ...patch }));
  };

  const handleSaveKeys = async (keys) => {
    try {
      const res = await fetch("/api/keys", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ keys }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to save keys");
      showToast(`Configured ${data.key_count} API key(s).`, "ok");
      await refreshAll();
    } catch (err) {
      showToast(err.message, "error");
    }
  };

  const handleUploadFiles = async (fileList) => {
    const form = new FormData();
    for (const f of fileList) {
      form.append("files", f);
    }
    form.append("chunk_size", String(config.chunkSize));
    form.append("chunk_overlap", String(config.chunkOverlap));
    form.append("embedding_model", config.embeddingModel);

    showToast(`Indexing ${fileList.length} file(s)...`);
    try {
      const res = await fetch("/api/documents/upload", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      showToast(`Indexed ${data.ingested.length} document(s).`, "ok");
      await refreshAll();
    } catch (err) {
      showToast(err.message, "error");
    }
  };

  const handleSaveRawText = async (title, text) => {
    if (!title || !text) {
      showToast("Please enter both title and text content.", "error");
      return false;
    }
    try {
      const res = await fetch("/api/documents/text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title,
          text,
          chunk_size: config.chunkSize,
          chunk_overlap: config.chunkOverlap,
          embedding_model: config.embeddingModel,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Ingestion failed");
      showToast(`Indexed "${title}".`, "ok");
      await refreshAll();
      return true;
    } catch (err) {
      showToast(err.message, "error");
      return false;
    }
  };

  const handleLoadSample = async () => {
    showToast("Indexing sample competition brief...");
    try {
      const res = await fetch("/api/documents/load-sample", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to load sample");
      showToast("Sample brief indexed!", "ok");
      await refreshAll();
    } catch (err) {
      showToast(err.message, "error");
    }
  };

  const handleClearDocs = async () => {
    try {
      const res = await fetch("/api/documents", { method: "DELETE" });
      if (!res.ok) throw new Error("Failed to clear knowledge base");
      showToast("Knowledge base cleared.", "ok");
      await refreshAll();
    } catch (err) {
      showToast(err.message, "error");
    }
  };

  const handleDeleteDoc = async (docId) => {
    try {
      const res = await fetch(`/api/documents/${encodeURIComponent(docId)}`, {
        method: "DELETE",
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Delete failed");
      showToast("Document removed.", "ok");
      await refreshAll();
    } catch (err) {
      showToast(err.message, "error");
    }
  };

  const handleSendQuestion = async (question) => {
    const userMsg = { id: `u-${Date.now()}`, role: "user", content: question };
    const assistantId = `a-${Date.now()}`;
    const assistantMsg = {
      id: assistantId,
      role: "assistant",
      content: "",
      sources: [],
      meta: null,
      error: null,
    };

    const historyPayload = messages
      .filter((m) => !m.error && m.content)
      .slice(-6)
      .map((m) => ({ role: m.role, content: m.content }));

    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setStreaming(true);

    try {
      const res = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          top_k: config.topK,
          model: config.model || "gemini-3.8-flash",
          embedding_model: config.embeddingModel,
          temperature: config.temperature,
          system_prompt: config.systemPrompt.trim() || null,
          history: historyPayload,
        }),
      });

      if (!res.ok || !res.body) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `Request failed (${res.status})`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          const dataLine = frame.split("\n").find((l) => l.startsWith("data: "));
          if (!dataLine) continue;

          const evt = JSON.parse(dataLine.slice(6));
          if (evt.type === "sources") {
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, sources: evt.sources || [] } : m))
            );
          } else if (evt.type === "chunk") {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, content: m.content + evt.text } : m
              )
            );
          } else if (evt.type === "done") {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, meta: { model: evt.model, latency_ms: evt.latency_ms } }
                  : m
              )
            );
          } else if (evt.type === "error") {
            throw new Error(evt.detail || "Generation error");
          }
        }
      }
    } catch (err) {
      setMessages((prev) =>
        prev.map((m) => (m.id === assistantId ? { ...m, error: err.message } : m))
      );
      showToast(err.message, "error");
    } finally {
      setStreaming(false);
    }
  };

  return (
    <div className="app-shell">
      <Sidebar
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        health={health}
        documents={documents}
        stats={stats}
        config={config}
        onConfigChange={updateConfig}
        onOpenKeysModal={() => setKeysModalOpen(true)}
        onOpenTextModal={() => setTextModalOpen(true)}
        onUploadFiles={handleUploadFiles}
        onLoadSample={handleLoadSample}
        onClearDocs={handleClearDocs}
        onDeleteDoc={handleDeleteDoc}
      />

      <ChatArea
        messages={messages}
        streaming={streaming}
        keysConfigured={health.keys_configured}
        activeModel={config.model}
        onOpenSidebar={() => setSidebarOpen(true)}
        onClearChat={() => setMessages([])}
        onSendQuestion={handleSendQuestion}
      />

      <div className="toast-container">
        {toasts.map((t) => (
          <div key={t.id} className={`toast ${t.type}`}>
            {t.message}
          </div>
        ))}
      </div>

      <KeysModal
        open={keysModalOpen}
        onClose={() => setKeysModalOpen(false)}
        onSave={handleSaveKeys}
      />

      <TextIngestModal
        open={textModalOpen}
        onClose={() => setTextModalOpen(false)}
        onSave={handleSaveRawText}
      />
    </div>
  );
}
