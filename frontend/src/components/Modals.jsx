import { useState } from "react";

export function KeysModal({ open, onClose, onSave }) {
  const [keysText, setKeysText] = useState("");
  const [saving, setSaving] = useState(false);

  if (!open) return null;

  const handleSave = async () => {
    setSaving(true);
    try {
      await onSave(keysText);
      onClose();
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="modal" role="dialog" aria-modal="true">
      <div className="modal-card">
        <div className="modal-header">
          <h3>Configure Gemini API Keys</h3>
          <button className="icon-btn" onClick={onClose} aria-label="Close modal">
            ✕
          </button>
        </div>
        <p className="muted small">
          Paste one key or multiple keys (comma or newline separated) for automatic round-robin &amp;
          429 rate-limit failover. Keys entered here live in server memory for this session; for
          persistence, set <code>GEMINI_API_KEY</code> or <code>GEMINI_API_KEYS</code> in{" "}
          <code>.env</code>.
        </p>
        <textarea
          rows={4}
          value={keysText}
          placeholder={"AIzaSy...\nAIzaSy..."}
          onChange={(e) => setKeysText(e.target.value)}
        />
        <div className="modal-footer">
          <button className="btn btn-ghost" onClick={onClose}>
            Cancel
          </button>
          <button className="btn btn-primary" onClick={handleSave} disabled={saving}>
            {saving ? "Saving..." : "Save Keys"}
          </button>
        </div>
      </div>
    </div>
  );
}

export function TextIngestModal({ open, onClose, onSave }) {
  const [title, setTitle] = useState("");
  const [content, setContent] = useState("");
  const [saving, setSaving] = useState(false);

  if (!open) return null;

  const handleSave = async () => {
    setSaving(true);
    try {
      const ok = await onSave(title.trim(), content.trim());
      if (ok) {
        setTitle("");
        setContent("");
        onClose();
      }
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="modal" role="dialog" aria-modal="true">
      <div className="modal-card">
        <div className="modal-header">
          <h3>Ingest Raw Text</h3>
          <button className="icon-btn" onClick={onClose} aria-label="Close modal">
            ✕
          </button>
        </div>
        <div className="form-grid">
          <label className="field">
            <span>Document Title</span>
            <input
              type="text"
              value={title}
              placeholder="e.g. Competition Rules v2"
              onChange={(e) => setTitle(e.target.value)}
            />
          </label>
          <label className="field">
            <span>Content</span>
            <textarea
              rows={8}
              value={content}
              placeholder="Paste rules, notes, FAQ, or documentation here..."
              onChange={(e) => setContent(e.target.value)}
            />
          </label>
        </div>
        <div className="modal-footer">
          <button className="btn btn-ghost" onClick={onClose}>
            Cancel
          </button>
          <button className="btn btn-primary" onClick={handleSave} disabled={saving}>
            {saving ? "Indexing..." : "Index Text"}
          </button>
        </div>
      </div>
    </div>
  );
}
