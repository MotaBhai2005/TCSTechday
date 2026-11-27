import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";

const STARTER_PROMPTS = [
  {
    label: "Summarize judging criteria",
    prompt: "Summarize the judging criteria and weights.",
  },
  {
    label: "Check submission rules",
    prompt: "What are the submission guidelines and deadline?",
  },
  {
    label: "Recommended RAG settings",
    prompt: "What Gemini models and chunk settings are recommended?",
  },
];

function normalizeMath(text) {
  if (!text) return "";
  // Normalize \[...\] and \(...\) delimiters so remark-math + KaTeX render them cleanly
  return text
    .replace(/\\\[([\s\S]*?)\\\]/g, (_, expr) => `\n$$\n${expr.trim()}\n$$\n`)
    .replace(/\\\(([\s\S]*?)\\\)/g, (_, expr) => `$${expr.trim()}$`);
}

function renderWithCitations(children) {
  if (typeof children === "string") {
    const parts = children.split(/(\[Source:[^\]]+\])/g);
    if (parts.length === 1) return children;
    return parts.map((part, idx) =>
      part.startsWith("[Source:") && part.endsWith("]") ? (
        <span key={idx} className="citation-pill">
          {part.slice(1, -1)}
        </span>
      ) : (
        part
      )
    );
  }
  if (Array.isArray(children)) {
    return children.map((child, idx) =>
      typeof child === "string" ? (
        <span key={idx}>{renderWithCitations(child)}</span>
      ) : (
        child
      )
    );
  }
  return children;
}

const MARKDOWN_COMPONENTS = {
  p: ({ children }) => <p>{renderWithCitations(children)}</p>,
  li: ({ children }) => <li>{renderWithCitations(children)}</li>,
  td: ({ children }) => <td>{renderWithCitations(children)}</td>,
};

export default function ChatArea({
  messages,
  streaming,
  keysConfigured,
  activeModel,
  onOpenSidebar,
  onClearChat,
  onSendQuestion,
}) {
  const [input, setInput] = useState("");
  const messagesEndRef = useRef(null);
  const textareaRef = useRef(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const submitQuestion = (text) => {
    const trimmed = text.trim();
    if (!trimmed || streaming) return;
    setInput("");
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }
    onSendQuestion(trimmed);
  };

  return (
    <main className="main-area">
      <header className="topbar">
        <div className="topbar-left">
          <button
            className="icon-btn mobile-only"
            onClick={onOpenSidebar}
            title="Open sidebar"
            aria-label="Open sidebar"
          >
            ☰
          </button>
          <span className={`status-dot ${keysConfigured ? "ok" : ""}`} />
          <span className="muted small">{activeModel}</span>
        </div>
        <div className="topbar-actions">
          <a href="/api" target="_blank" rel="noopener noreferrer" className="btn btn-ghost btn-sm">
            API Endpoints ↗
          </a>
          <button className="btn btn-ghost btn-sm" onClick={onClearChat}>
            Clear Chat
          </button>
        </div>
      </header>

      <section className="chat-messages">
        {!messages.length ? (
          <div className="empty-state">
            <div className="empty-icon">✦</div>
            <h2>Ask anything over your documents</h2>
            <p>
              Upload PDFs, Word docs, Markdown, CSVs, or load the sample brief from the sidebar.
              Responses stream live with grounded inline source citations.
            </p>
            <div className="starter-chips">
              {STARTER_PROMPTS.map((item) => (
                <button
                  key={item.label}
                  className="chip"
                  onClick={() => submitQuestion(item.prompt)}
                >
                  {item.label}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg) => (
            <div key={msg.id} className={`msg msg-${msg.role}`}>
              {msg.role === "user" ? (
                <div className="msg-bubble">{msg.content}</div>
              ) : (
                <>
                  <div className="msg-bubble">
                    {msg.error ? (
                      <div className="msg-body">
                        <p style={{ color: "#fca5a5" }}>
                          <strong>Error:</strong> {msg.error}
                        </p>
                      </div>
                    ) : msg.content ? (
                      <div className="msg-body">
                        <ReactMarkdown
                          remarkPlugins={[remarkGfm, remarkMath]}
                          rehypePlugins={[rehypeKatex]}
                          components={MARKDOWN_COMPONENTS}
                        >
                          {normalizeMath(msg.content)}
                        </ReactMarkdown>
                      </div>
                    ) : (
                      <div className="msg-body">
                        <span className="muted">Retrieving context &amp; thinking...</span>
                      </div>
                    )}

                    {msg.sources?.length > 0 && (
                      <details className="sources-box">
                        <summary>Retrieved Sources ({msg.sources.length})</summary>
                        <div className="sources-list">
                          {msg.sources.map((src, idx) => (
                            <div
                              key={`${src.doc_id}-${src.chunk_index}-${idx}`}
                              className="source-card"
                            >
                              <div className="source-card-header">
                                <span>
                                  {src.filename} • Chunk #{src.chunk_index}
                                </span>
                                <span className="badge">{(src.score * 100).toFixed(1)}% match</span>
                              </div>
                              <div className="source-snippet">{src.text}</div>
                            </div>
                          ))}
                        </div>
                      </details>
                    )}
                  </div>

                  {msg.meta && (
                    <div className="msg-meta">
                      {msg.meta.model} • {msg.meta.latency_ms} ms
                    </div>
                  )}
                </>
              )}
            </div>
          ))
        )}
        <div ref={messagesEndRef} />
      </section>

      <footer className="composer-wrap">
        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault();
            submitQuestion(input);
          }}
        >
          <textarea
            ref={textareaRef}
            rows={1}
            value={input}
            placeholder="Ask a question about your uploaded documents... (Enter to send, Shift+Enter for newline)"
            onChange={(e) => {
              setInput(e.target.value);
              e.target.style.height = "auto";
              e.target.style.height = `${Math.min(e.target.scrollHeight, 160)}px`;
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                submitQuestion(input);
              }
            }}
            required
          />
          <button type="submit" className="btn btn-primary" disabled={streaming}>
            {streaming ? "..." : "Send"}
          </button>
        </form>
      </footer>
    </main>
  );
}
