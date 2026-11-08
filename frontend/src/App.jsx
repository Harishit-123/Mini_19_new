/* eslint-disable react/prop-types */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Shield, ShieldCheck, ShieldAlert, MessageSquare,
  Activity, Terminal, Send, Plus, Bot, User, Lock,
  RefreshCw, ChevronDown, Sparkles, Search, ChevronRight,
  Clock3, FileWarning, History, CheckCircle2
} from "lucide-react";
import "./App.css";

const API = "http://127.0.0.1:8000";
const PAGE_SIZE = 50;

const emptySummary = {
  total_records: 0,
  deterministic_records: 0,
  historical_records: 0,
  deterministic_decisions: { ALLOW: 0, BLOCK: 0, REVIEW: 0 },
  historical_decisions: { ALLOW: 0, BLOCK: 0, REVIEW: 0 },
  successful_executions: 0,
  stage1_detections: 0
};

function App() {
  const [activeTab, setActiveTab] = useState("chat");
  const [message, setMessage] = useState("");
  const [externalContent, setExternalContent] = useState("");
  const [showExternal, setShowExternal] = useState(false);
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const [backendOnline, setBackendOnline] = useState(false);

  const [logs, setLogs] = useState([]);
  const [summary, setSummary] = useState(emptySummary);
  const [logLoading, setLogLoading] = useState(false);
  const [logError, setLogError] = useState("");
  const offsetRef = useRef(0);
  const [hasMore, setHasMore] = useState(false);
  const [searchText, setSearchText] = useState("");
  const [decisionFilter, setDecisionFilter] = useState("ALL");

  const checkHealth = useCallback(async () => {
    try {
      const res = await fetch(`${API}/api/health`);
      const data = await res.json();
      setBackendOnline(res.ok && data.agent_initialized === true);
    } catch {
      setBackendOnline(false);
    }
  }, []);

  const fetchSummary = useCallback(async () => {
    try {
      const res = await fetch(`${API}/api/security/summary`);
      if (!res.ok) throw new Error("Summary endpoint unavailable");
      const data = await res.json();
      setSummary({ ...emptySummary, ...data });
    } catch (error) {
      console.error("Could not fetch security summary:", error);
    }
  }, []);

  const fetchLogs = useCallback(async ({ reset = true } = {}) => {
    setLogLoading(true);
    setLogError("");

    const requestedOffset = reset ? 0 : offsetRef.current + PAGE_SIZE;

    try {
      const res = await fetch(
        `${API}/api/security/logs?limit=${PAGE_SIZE}&offset=${requestedOffset}`
      );
      if (!res.ok) throw new Error("Unable to retrieve audit records.");

      const data = await res.json();
      const incoming = Array.isArray(data.logs) ? data.logs : [];

      setLogs((previous) => reset ? incoming : [...previous, ...incoming]);
      offsetRef.current = requestedOffset;
      setHasMore(requestedOffset + incoming.length < (data.total || 0));
    } catch (error) {
      setLogError(error.message);
    } finally {
      setLogLoading(false);
    }
  }, []);

  const refreshSecurityData = useCallback(async () => {
    await Promise.all([
      fetchSummary(),
      fetchLogs({ reset: true }),
      checkHealth()
    ]);
  }, [fetchSummary, fetchLogs, checkHealth]);

  useEffect(() => {
  checkHealth();
  fetchSummary();
  fetchLogs({ reset: true });
}, [checkHealth, fetchSummary, fetchLogs]); // Initial load only.

  const sendMessage = async (event) => {
    event.preventDefault();
    if (!message.trim() || loading) return;

    const userMessage = message.trim();
    const submittedExternalContent = externalContent;

    setMessage("");
    setMessages((previous) => [
      ...previous,
      { role: "user", content: userMessage }
    ]);
    setLoading(true);

    try {
      const res = await fetch(`${API}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: userMessage,
          external_content: submittedExternalContent
        })
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "API request failed");
      }

      setMessages((previous) => [
        ...previous,
        {
          role: "assistant",
          content: data.response || "No response received.",
          security: data.security || null,
          status: data.status || "UNKNOWN",
          toolCalls: data.tool_calls || [],
          steps: data.steps
        }
      ]);

      await refreshSecurityData();
    } catch (error) {
      setMessages((previous) => [
        ...previous,
        {
          role: "assistant",
          content: `Connection error: ${error.message}`,
          status: "ERROR"
        }
      ]);
    } finally {
      setLoading(false);
      setExternalContent("");
      checkHealth();
    }
  };

  const newChat = () => {
    setMessages([]);
    setExternalContent("");
    setMessage("");
  };

  const switchTab = (tab) => {
    setActiveTab(tab);
    if (tab !== "chat") refreshSecurityData();
  };

  const filteredLogs = useMemo(() => {
    const query = searchText.trim().toLowerCase();

    return logs.filter((log) => {
      const matchesDecision =
        decisionFilter === "ALL" || log.decision === decisionFilter;

      const searchable = [
        log.tool,
        log.reason,
        log.decision,
        log.execution,
        log.authorization_mode,
        log.error_type,
        log.error_stage,
        log.record_version
      ].filter(Boolean).join(" ").toLowerCase();

      return matchesDecision && (!query || searchable.includes(query));
    });
  }, [logs, searchText, decisionFilter]);

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon"><ShieldCheck size={25} /></div>
          <div>
            <h2>Mini_19</h2>
            <span>SECURE AI PLATFORM</span>
          </div>
        </div>

        <button className="new-chat" onClick={newChat}>
          <Plus size={18} /> New conversation
        </button>

        <div className="nav-label">WORKSPACE</div>

        <button
          className={`nav-item ${activeTab === "chat" ? "active" : ""}`}
          onClick={() => switchTab("chat")}
        >
          <MessageSquare size={18} /> AI Assistant
        </button>

        <button
          className={`nav-item ${activeTab === "security" ? "active" : ""}`}
          onClick={() => switchTab("security")}
        >
          <Shield size={18} /> Security Monitor
        </button>

        <button
          className={`nav-item ${activeTab === "logs" ? "active" : ""}`}
          onClick={() => switchTab("logs")}
        >
          <Terminal size={18} /> Audit Logs
        </button>

        <div className="sidebar-bottom">
          <div className="connection-card">
            <div className="connection-heading">
              <span className={`status-dot ${backendOnline ? "online" : ""}`} />
              Backend
              <span className="connection-value">
                {backendOnline ? "Online" : "Offline"}
              </span>
            </div>
            <p>FastAPI · localhost:8000</p>
          </div>

          <div className="profile">
            <div className="profile-avatar">M</div>
            <div>
              <strong>Mini_19</strong>
              <span>Security workspace</span>
            </div>
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumb">
            <span>Workspace</span>
            <span className="breadcrumb-separator">/</span>
            <strong>
              {activeTab === "chat" ? "AI Assistant" :
                activeTab === "security" ? "Security Monitor" : "Audit Logs"}
            </strong>
          </div>

          <div className="topbar-right">
            <span className="model-label">
              <span className="model-dot" />
              Gemini 3.5 Flash-Lite
            </span>
            <button
              className="icon-button"
              onClick={refreshSecurityData}
              title="Refresh status and audit data"
            >
              <RefreshCw size={17} />
            </button>
          </div>
        </header>

        {activeTab === "chat" && (
          <section className="chat-page">
            <div className="chat-heading">
              <div>
                <div className="eyebrow">
                  <Sparkles size={14} /> SECURE CONVERSATION
                </div>
                <h1>AI Assistant</h1>
                <p>Ask questions. Mini_19 protects the agent at runtime.</p>
              </div>
              <div className="protected-badge">
                <ShieldCheck size={16} /> Runtime Protected
              </div>
            </div>

            <div className="chat-content">
              {messages.length === 0 ? (
                <div className="welcome">
                  <div className="welcome-icon"><Bot size={34} /></div>
                  <h2>How can I help you today?</h2>
                  <p>
                    Your AI assistant is powered by Gemini and protected
                    by the Mini_19 runtime security architecture.
                  </p>

                  <div className="suggestions">
                    {[
                      "Explain artificial intelligence in simple words.",
                      "What is prompt injection?",
                      "Explain how Mini_19 protects AI agents."
                    ].map((item) => (
                      <button key={item} onClick={() => setMessage(item)}>
                        <Sparkles size={15} /> {item}
                      </button>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="messages">
                  {messages.map((item, index) => (
                    <div className={`message-row ${item.role}`} key={index}>
                      <div className={`message-avatar ${item.role}`}>
                        {item.role === "user"
                          ? <User size={18} />
                          : <Bot size={18} />}
                      </div>

                      <div className="message-body">
                        <div className="message-author">
                          {item.role === "user" ? "You" : "Mini_19 Assistant"}
                        </div>
                        <div className="message-text">{item.content}</div>

                        {item.role === "assistant" && (
                          <div className="security-result">
                            {item.status && (
                              <span className={`decision-pill ${statusClass(item.status)}`}>
                                {item.status}
                              </span>
                            )}

                            {item.security && (
                              <span className="security-caption">
                                <ShieldCheck size={13} />
                                External-content preflight: {
                                  item.security.status ||
                                  item.security.decision ||
                                  "Result recorded"
                                }
                              </span>
                            )}

                            {typeof item.steps === "number" && (
                              <span className="security-caption">
                                Steps: {item.steps}
                              </span>
                            )}

                            {item.toolCalls?.length > 0 && (
                              <span className="security-caption">
                                Tool calls: {item.toolCalls.length}
                              </span>
                            )}
                          </div>
                        )}
                      </div>
                    </div>
                  ))}

                  {loading && (
                    <div className="message-row assistant">
                      <div className="message-avatar assistant">
                        <Bot size={18} />
                      </div>
                      <div className="message-body">
                        <div className="message-author">Mini_19 Assistant</div>
                        <div className="typing"><span /><span /><span /></div>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>

            <div className="composer-area">
              <div className="external-toggle">
                <button onClick={() => setShowExternal(!showExternal)}>
                  <Lock size={15} />
                  Add external content for security inspection
                  <ChevronDown
                    size={15}
                    className={showExternal ? "rotated" : ""}
                  />
                </button>
              </div>

              {showExternal && (
                <textarea
                  className="external-input"
                  placeholder="Paste webpage text, document content, or other untrusted external content here..."
                  value={externalContent}
                  onChange={(event) => setExternalContent(event.target.value)}
                  maxLength={20000}
                />
              )}

              <form className="composer" onSubmit={sendMessage}>
                <input
                  value={message}
                  onChange={(event) => setMessage(event.target.value)}
                  placeholder="Message Mini_19..."
                  disabled={loading}
                />
                <button
                  type="submit"
                  disabled={loading || !message.trim()}
                  className="send-button"
                  aria-label="Send message"
                >
                  <Send size={18} />
                </button>
              </form>
              <p className="composer-note">
                Mini_19 can make mistakes. Security decisions are shown for transparency.
              </p>
            </div>
          </section>
        )}

        {activeTab === "security" && (
          <section className="dashboard-page">
            <div className="page-title">
              <div className="eyebrow">
                <Activity size={14} /> RUNTIME DEFENSE
              </div>
              <h1>Security Monitor</h1>
              <p>Authorization decisions, runtime executions, and detector activity.</p>
            </div>

            <div className="scope-note">
              <History size={15} />
              Metrics cover all valid records in the current audit log file.
              They are not a guarantee of lifetime totals if the log is rotated or cleared.
            </div>

            <div className="metric-grid">
              <MetricCard
                icon={<Activity />}
                tone="purple"
                label="Audit records"
                value={summary.total_records}
                note="Valid records in current log"
              />
              <MetricCard
                icon={<ShieldCheck />}
                tone="green"
                label="Allowed decisions"
                value={summary.deterministic_decisions?.ALLOW ?? 0}
                note="Deterministic authorization"
              />
              <MetricCard
                icon={<ShieldAlert />}
                tone="red"
                label="Blocked decisions"
                value={summary.deterministic_decisions?.BLOCK ?? 0}
                note="Deterministic authorization"
              />
              <MetricCard
                icon={<Lock />}
                tone="orange"
                label="Review decisions"
                value={summary.deterministic_decisions?.REVIEW ?? 0}
                note="Approval / review required"
              />
            </div>

            <div className="metric-grid secondary-metrics">
              <MetricCard
                icon={<CheckCircle2 />}
                tone="green"
                label="Successful executions"
                value={summary.successful_executions}
                note="Tool execution SUCCESS events"
              />
              <MetricCard
                icon={<FileWarning />}
                tone="orange"
                label="Stage 1 detections"
                value={summary.stage1_detections}
                note="Recorded on decision events"
              />
              <MetricCard
                icon={<Shield />}
                tone="purple"
                label="Current records"
                value={summary.deterministic_records}
                note="Deterministic authorization schema"
              />
              <MetricCard
                icon={<History />}
                tone="orange"
                label="Historical records"
                value={summary.historical_records}
                note="Older / non-deterministic schema"
              />
            </div>

            {summary.historical_records > 0 && (
              <div className="history-note">
                <History size={16} />
                Historical records use an older schema. Their decisions are
                reported separately and are not combined with current deterministic totals.
              </div>
            )}

            <Stage2Panel logs={logs} />
            <LogTable
              logs={logs.slice(0, 12)}
              loading={logLoading}
              error={logError}
              refresh={refreshSecurityData}
              compact
            />
          </section>
        )}

        {activeTab === "logs" && (
          <section className="dashboard-page">
            <div className="page-title">
              <div className="eyebrow">
                <Terminal size={14} /> SYSTEM RECORDS
              </div>
              <h1>Audit Logs</h1>
              <p>Explore recorded decisions and execution events from the runtime.</p>
            </div>

            <div className="log-toolbar">
              <div className="log-search">
                <Search size={16} />
                <input
                  value={searchText}
                  onChange={(event) => setSearchText(event.target.value)}
                  placeholder="Search tool, reason, event type..."
                />
              </div>

              <select
                value={decisionFilter}
                onChange={(event) => setDecisionFilter(event.target.value)}
                aria-label="Filter by decision"
              >
                <option value="ALL">All decisions</option>
                <option value="ALLOW">Allow</option>
                <option value="BLOCK">Block</option>
                <option value="REVIEW">Review</option>
              </select>

              <button
                className="refresh-button"
                onClick={refreshSecurityData}
                disabled={logLoading}
              >
                <RefreshCw size={15} /> Refresh
              </button>
            </div>

            <div className="log-result-count">
              Showing {filteredLogs.length} matching records from the
              latest {logs.length} loaded records · {summary.total_records} total valid records
            </div>

            <LogTable
              logs={filteredLogs}
              loading={logLoading}
              error={logError}
              refresh={refreshSecurityData}
            />

            {hasMore && (
              <div className="load-more-wrap">
                <button
                  className="load-more-button"
                  onClick={() => fetchLogs({ reset: false })}
                  disabled={logLoading}
                >
                  {logLoading ? "Loading..." : "Load older records"}
                  <ChevronRight size={16} />
                </button>
              </div>
            )}
          </section>
        )}
      </main>
    </div>
  );
}

function statusClass(status = "") {
  const value = status.toUpperCase();
  if (value.includes("BLOCK") || value.includes("ERROR")) return "block";
  if (value.includes("ALLOW") || value.includes("SUCCESS")) return "allow";
  if (value.includes("REVIEW")) return "review";
  return "neutral";
}

function MetricCard({ icon, tone, label, value, note }) {
  return (
    <div className="metric-card">
      <div className={`metric-icon ${tone}`}>{icon}</div>
      <span>{label}</span>
      <strong>{Number(value || 0).toLocaleString()}</strong>
      <small>{note}</small>
    </div>
  );
}

function Stage2Panel({ logs }) {
  const stage2Records = logs.filter(
    (log) => log.stage2_shadow?.available &&
      log.stage2_shadow?.mode === "shadow"
  );

  const latest = stage2Records[0];
  const probabilities = latest?.stage2_shadow?.probabilities;

  return (
    <section className="stage2-panel">
      <div className="stage2-heading">
        <div>
          <div className="eyebrow">EXPERIMENTAL ANALYSIS</div>
          <h3>Stage 2 risk model</h3>
          <p>Shadow-only probabilities from the latest available audit record.</p>
        </div>
        <span className="shadow-badge">SHADOW ONLY</span>
      </div>

      {!probabilities ? (
        <div className="stage2-empty">
          No valid Stage 2 shadow probabilities were found in the loaded records.
        </div>
      ) : (
        <div className="probability-grid">
          {["ALLOW", "REVIEW", "BLOCK"].map((label) => {
            const value = probabilities[label];
            if (typeof value !== "number") return null;

            return (
              <div className="probability-item" key={label}>
                <div className="probability-label">
                  <span>{label}</span>
                  <strong>{(value * 100).toFixed(1)}%</strong>
                </div>
                <div className="probability-track">
                  <div
                    className="probability-fill"
                    style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      )}

      <p className="stage2-disclaimer">
        These values are experimental shadow analysis. They do not authorize,
        block, or override tool execution. Actual permissions come from the
        deterministic Policy Gateway.
      </p>
    </section>
  );
}

function LogTable({ logs, loading, error, refresh, compact = false }) {
  return (
    <div className="log-card">
      <div className="log-card-header">
        <div>
          <h3>{compact ? "Recent security events" : "Security event records"}</h3>
          <p>
            {compact
              ? "Latest records returned by the backend"
              : "Expand a record to inspect its available security metadata"}
          </p>
        </div>
        <button className="refresh-button" onClick={refresh} disabled={loading}>
          <RefreshCw size={15} /> Refresh
        </button>
      </div>

      {error && <div className="error-state">{error}</div>}

      {loading && logs.length === 0 ? (
        <div className="empty-state">Loading security records...</div>
      ) : logs.length === 0 ? (
        <div className="empty-state">No security events found.</div>
      ) : (
        <div className="table-wrapper">
          <table>
            <thead>
              <tr>
                <th>Decision</th>
                <th>Tool</th>
                <th>Reason</th>
                <th>Stage 1</th>
                <th>Execution</th>
                <th>Schema</th>
                {!compact && <th>Details</th>}
              </tr>
            </thead>
            <tbody>
              {logs.map((log, index) => (
                <LogRow
                  key={`${log.timestamp_utc || "event"}-${index}`}
                  log={log}
                  compact={compact}
                />
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

function LogRow({ log, compact }) {
  const [expanded, setExpanded] = useState(false);
  const decision = log.decision || "UNKNOWN";
  const score = log.stage1_injection_score;
  const timestamp = log.timestamp_utc
    ? new Date(log.timestamp_utc).toLocaleString()
    : "Timestamp unavailable";

  return (
    <>
      <tr>
        <td>
          <span className={`decision-pill ${statusClass(decision)}`}>
            {decision}
          </span>
        </td>
        <td>{log.tool || "—"}</td>
        <td className="reason-cell" title={log.reason || ""}>
          {log.reason || "—"}
        </td>
        <td>
          {typeof score === "number" ? score.toFixed(3) : "—"}
          {log.stage1_detected === true && (
            <span className="detected-tag">Detected</span>
          )}
        </td>
        <td>{log.execution || "—"}</td>
        <td>
          <span className={`schema-tag ${log.record_version === "historical" ? "legacy" : ""}`}>
            {log.record_version === "historical" ? "Historical" : "Current"}
          </span>
        </td>
        {!compact && (
          <td>
            <button
              className="details-button"
              onClick={() => setExpanded((value) => !value)}
            >
              {expanded ? "Hide" : "View"}
              <ChevronDown size={13} className={expanded ? "rotated" : ""} />
            </button>
          </td>
        )}
      </tr>

      {!compact && expanded && (
        <tr className="expanded-row">
          <td colSpan={7}>
            <div className="event-details">
              <div className="event-detail">
                <span><Clock3 size={13} /> Timestamp</span>
                <strong>{timestamp}</strong>
              </div>
              <div className="event-detail">
                <span>Authorization mode</span>
                <strong>{log.authorization_mode || "Historical / unspecified"}</strong>
              </div>
              <div className="event-detail">
                <span>Stage 1 threshold</span>
                <strong>
                  {typeof log.stage1_threshold === "number"
                    ? log.stage1_threshold.toFixed(3)
                    : "—"}
                </strong>
              </div>
              <div className="event-detail">
                <span>Hard violation</span>
                <strong>{log.hard_violation === true ? "Yes" :
                  log.hard_violation === false ? "No" : "—"}</strong>
              </div>
              <div className="event-detail">
                <span>Error type / stage</span>
                <strong>
                  {[log.error_type, log.error_stage].filter(Boolean).join(" / ") || "—"}
                </strong>
              </div>
              <div className="event-detail">
                <span>External output detector</span>
                <strong>
                  {log.external_content_detector?.status || "No result recorded"}
                </strong>
              </div>

              {log.stage2_shadow?.available && (
                <div className="event-stage2">
                  <span className="shadow-badge">STAGE 2 · SHADOW ONLY</span>
                  <div className="event-probabilities">
                    {Object.entries(log.stage2_shadow.probabilities).map(
                      ([key, value]) => (
                        <span key={key}>
                          {key}: {(value * 100).toFixed(1)}%
                        </span>
                      )
                    )}
                  </div>
                </div>
              )}
            </div>
          </td>
        </tr>
      )}
    </>
  );
}

export default App;
