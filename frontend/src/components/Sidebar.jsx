import { useRef, useState } from "react";

const MODEL_OPTIONS = [
  "gemini-2.5-flash",
  "gemini-2.5-pro",
  "gemini-2.0-flash",
];

export default function Sidebar({
  open,
  onClose,
  health,
  documents,
  stats,
  config,
  onConfigChange,
  onOpenKeysModal,
  onOpenTextModal,
  onUploadFiles,
  onLoadSample,
  onClearDocs,
  onDeleteDoc,
}) {
  const fileInputRef = useRef(null);
  const [dragOver, setDragOver] = useState(false);

  const isCustomModel = !MODEL_OPTIONS.includes(config.model);

  const handleDrop = (e) => {
    e.preventDefault();
    setDragOver(false);
    if (e.dataTransfer.files?.length) {
      onUploadFiles(e.dataTransfer.files);
    }
  };

  return (
    <aside className={`sidebar ${open ? "open" : ""}`}>
      <div className="sidebar-header">
        <div className="brand">
          <div className="brand-mark">G</div>
          <div>
            <h1>Gemini RAG</h1>
            <p className="subtitle">React + Python Boilerplate</p>
          </div>
        </div>
        <button
          className="icon-btn mobile-only"
          onClick={onClose}
          title="Close sidebar"
          aria-label="Close sidebar"
        >
          ✕
        </button>
      </div>

      {/* API Key Pool */}
      <section className="panel">
        <div className="panel-header">
          <h2>Gemini API Keys</h2>
          <span className={`badge ${health.keys_configured ? "badge-ok" : "badge-warn"}`}>
            {health.keys_configured ? `${health.key_count} active` : "Not set"}
          </span>
        </div>
        <p className="muted small">
          {health.keys_configured
            ? `Keys: ${(health.key_previews || []).join(", ")}`
            : "Configure via .env or add session keys below."}
        </p>
        <button className="btn btn-secondary btn-full" onClick={onOpenKeysModal}>
          Configure API Keys
        </button>
      </section>

      {/* Knowledge Base */}
      <section className="panel">
        <div className="panel-header">
          <h2>Knowledge Base</h2>
          <span className="badge">
            {stats.document_count} docs • {stats.chunk_count} chunks
          </span>
        </div>

        <div
          className={`drop-zone ${dragOver ? "dragover" : ""}`}
          tabIndex={0}
          onClick={() => fileInputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={handleDrop}
        >
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".pdf,.docx,.txt,.md,.csv,.json,.py,.log"
            hidden
            onChange={(e) => {
              if (e.target.files?.length) onUploadFiles(e.target.files);
              e.target.value = "";
            }}
          />
          <div className="drop-zone-content">
            <strong>Drop files or click to upload</strong>
            <span>PDF, DOCX, MD, TXT, CSV, JSON</span>
          </div>
        </div>

        <div className="btn-row">
          <button className="btn btn-secondary btn-sm" onClick={onOpenTextModal}>
            Paste Text
          </button>
          <button className="btn btn-secondary btn-sm" onClick={onLoadSample}>
            Load Sample
          </button>
          <button
            className="btn btn-danger-ghost btn-sm"
            onClick={onClearDocs}
            title="Clear all documents"
          >
            Clear
          </button>
        </div>

        <div className="doc-list">
          {!documents.length ? (
            <p className="muted small empty-hint">No documents indexed yet.</p>
          ) : (
            documents.map((doc) => (
              <div key={doc.doc_id} className="doc-item">
                <div className="doc-meta">
                  <span className="doc-name" title={doc.filename}>
                    {doc.filename}
                  </span>
                  <span className="doc-sub">
                    {doc.chunk_count} chunks • {doc.char_count.toLocaleString()} chars
                  </span>
                </div>
                <button
                  className="icon-btn"
                  title="Remove document"
                  aria-label={`Remove ${doc.filename}`}
                  onClick={() => onDeleteDoc(doc.doc_id)}
                >
                  ✕
                </button>
              </div>
            ))
          )}
        </div>
      </section>

      {/* RAG Settings */}
      <section className="panel">
        <details open>
          <summary className="panel-header clickable">
            <h2>RAG Settings</h2>
            <span className="muted small">Parameters</span>
          </summary>

          <div className="form-grid">
            <label className="field">
              <span>Generation Model</span>
              <select
                value={isCustomModel ? "__custom__" : config.model}
                onChange={(e) => {
                  const val = e.target.value;
                  onConfigChange({
                    model: val === "__custom__" ? config.customModel || "gemini-2.5-flash-lite" : val,
                  });
                }}
              >
                {MODEL_OPTIONS.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
                <option value="__custom__">Custom model...</option>
              </select>
            </label>

            {isCustomModel && (
              <label className="field">
                <span>Custom Model ID</span>
                <input
                  type="text"
                  value={config.model}
                  placeholder="e.g. gemini-2.5-flash-lite"
                  onChange={(e) =>
                    onConfigChange({ model: e.target.value, customModel: e.target.value })
                  }
                />
              </label>
            )}

            <label className="field">
              <span>Embedding Model</span>
              <select
                value={config.embeddingModel}
                onChange={(e) => onConfigChange({ embeddingModel: e.target.value })}
              >
                <option value="gemini-embedding-001">gemini-embedding-001</option>
                <option value="text-embedding-004">text-embedding-004</option>
              </select>
            </label>

            <label className="field">
              <span>
                Top-K Chunks: <strong>{config.topK}</strong>
              </span>
              <input
                type="range"
                min="1"
                max="12"
                value={config.topK}
                onChange={(e) => onConfigChange({ topK: Number(e.target.value) })}
              />
            </label>

            <label className="field">
              <span>
                Temperature: <strong>{config.temperature}</strong>
              </span>
              <input
                type="range"
                min="0"
                max="1.5"
                step="0.1"
                value={config.temperature}
                onChange={(e) => onConfigChange({ temperature: Number(e.target.value) })}
              />
            </label>

            <div className="two-col">
              <label className="field">
                <span>Chunk Size</span>
                <input
                  type="number"
                  min="100"
                  max="8000"
                  value={config.chunkSize}
                  onChange={(e) => onConfigChange({ chunkSize: Number(e.target.value) })}
                />
              </label>
              <label className="field">
                <span>Overlap</span>
                <input
                  type="number"
                  min="0"
                  max="2000"
                  value={config.chunkOverlap}
                  onChange={(e) => onConfigChange({ chunkOverlap: Number(e.target.value) })}
                />
              </label>
            </div>

            <label className="field">
              <span>System Prompt</span>
              <textarea
                rows={3}
                value={config.systemPrompt}
                onChange={(e) => onConfigChange({ systemPrompt: e.target.value })}
              />
            </label>
          </div>
        </details>
      </section>
    </aside>
  );
}
