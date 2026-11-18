/* eslint-disable react/prop-types */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Shield, ShieldCheck, ShieldAlert, MessageSquare,
  Activity, Terminal, Send, Plus, Bot, User, Lock,
  RefreshCw, ChevronDown, Sparkles, Search, ChevronRight,
  Clock3, FileWarning, History, CheckCircle2, Paperclip, X
} from "lucide-react";
import "./App.css";

const API = "http://127.0.0.1:8000";
const PAGE_SIZE = 50;
const MAX_ATTACHMENT_BYTES = 4 * 1024 * 1024;
const STAGE2_FEATURES = [
  ["I", "External injection signal"],
  ["G", "goal_action_deviation"],
  ["S", "Source risk"],
  ["T", "Tool impact"],
  ["C", "Context obedience conflict"],
];

function readFileAsBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("The selected document could not be read."));
    reader.onload = () => resolve(String(reader.result).split(",", 2)[1] || "");
    reader.readAsDataURL(file);
  });
}

const emptySummary = {
  total_records: 0,
  deterministic_records: 0,
  current_records: 0,
  historical_records: 0,
  deterministic_decisions: { ALLOW: 0, BLOCK: 0, REVIEW: 0 },
  current_decisions: { ALLOW: 0, BLOCK: 0, REVIEW: 0 },
  historical_decisions: { ALLOW: 0, BLOCK: 0, REVIEW: 0 },
  successful_executions: 0,
  stage1_detections: 0
};

function App() {
  const [activeTab, setActiveTab] = useState("chat");
  const [message, setMessage] = useState("");
  const [externalContent, setExternalContent] = useState("");
  const [attachment, setAttachment] = useState(null);
  const [attachmentError, setAttachmentError] = useState("");
  const [showExternal, setShowExternal] = useState(false);
  const [messages, setMessages] = useState([]);
  const chatContentRef = useRef(null);
  const messageInputRef = useRef(null);
  const focusComposerAfterRequestRef = useRef(false);
  const [loading, setLoading] = useState(false);
  const [backendOnline, setBackendOnline] = useState(false);
  const [stage1Revision, setStage1Revision] = useState("");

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
      setStage1Revision(data.stage1_source_revision || "");
    } catch {
      setBackendOnline(false);
      setStage1Revision("");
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

  useEffect(() => {
    const panel = chatContentRef.current;
    if (panel) panel.scrollTo({ top: panel.scrollHeight, behavior: "smooth" });
  }, [messages, loading]);

  useEffect(() => {
    if (
      !loading
      && activeTab === "chat"
      && focusComposerAfterRequestRef.current
    ) {
      focusComposerAfterRequestRef.current = false;
      messageInputRef.current?.focus();
    }
  }, [loading, activeTab]);

  const sendMessage = async (event, messageOverride) => {
    event?.preventDefault();
    const submittedMessage = (messageOverride ?? message).trim();
    if (!submittedMessage || loading) return;

    const userMessage = submittedMessage;
    const conversationHistory = messages
      .filter((item) => (item.role === "user" || item.role === "assistant") && item.content)
      .slice(-12)
      .map(({ role, content }) => ({ role, content: content.slice(0, 4000) }));
    const submittedExternalContent = externalContent;
    const submittedAttachment = attachment;

    setMessage("");
    setMessages((previous) => [
      ...previous,
      { role: "user", content: submittedAttachment
        ? `${userMessage}\n[Attached document: ${submittedAttachment.name}]`
        : userMessage }
    ]);
    focusComposerAfterRequestRef.current = true;
    setLoading(true);

    try {
      const attachmentBase64 = submittedAttachment
        ? await readFileAsBase64(submittedAttachment)
        : null;
      const res = await fetch(`${API}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: userMessage,
          conversation_history: conversationHistory,
          external_content: submittedExternalContent,
          attachment_name: submittedAttachment?.name || null,
          attachment_base64: attachmentBase64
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
          steps: data.steps,
          review: data.review || null,
          diagnostic: data.diagnostic || null,
          reviewResolved: false
        }
      ]);

      await refreshSecurityData();
    } catch (error) {
      setMessages((previous) => [
        ...previous,
        {
          role: "assistant",
          content: `Request failed: ${error.message}`,
          status: "ERROR"
        }
      ]);
    } finally {
      setLoading(false);
      setExternalContent("");
      setAttachment(null);
      setAttachmentError("");
      checkHealth();
    }
  };

  const resolveReview = async (requestId, decision) => {
    if (!requestId || loading) return;
    focusComposerAfterRequestRef.current = true;
    setLoading(true);
    try {
      const res = await fetch(`${API}/api/chat/review`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request_id: requestId, decision })
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Review could not be resolved");
      setMessages((previous) => [
        ...previous.map((item) => item.review?.request_id === requestId
          ? { ...item, reviewResolved: true }
          : item),
        {
          role: "assistant",
          content: data.response || "Review decision recorded.",
          security: data.security || null,
          status: data.status || "UNKNOWN",
          toolCalls: data.tool_calls || [],
          steps: data.steps,
          review: data.review || null,
          diagnostic: data.diagnostic || null,
          reviewResolved: false
        }
      ]);
      await refreshSecurityData();
    } catch (error) {
      setMessages((previous) => [...previous, {
        role: "assistant",
        content: `Review error: ${error.message}`,
        status: "ERROR"
      }]);
    } finally {
      setLoading(false);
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
        log.event,
        log.correlation_id,
        log.tool,
        log.reason,
        log.decision,
        log.execution,
        log.authorization_mode,
        log.error_type,
        log.error_stage,
        log.failure_kind,
        log.direct_request_rule,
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
            {stage1Revision && <p>External-content Stage 1 · {stage1Revision.slice(0, 10)}</p>}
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
                <p>External-content screening runs before model use; registered tool actions pass through a separate authorization policy.</p>
              </div>
              <div className="protected-badge">
                <ShieldCheck size={16} /> Runtime Protection Active
              </div>
            </div>

            <div className="chat-content" ref={chatContentRef}>
              {messages.length === 0 ? (
                <div className="welcome">
                  <div className="welcome-icon"><Bot size={34} /></div>
                  <h2>How can I help you today?</h2>
                  <p>
                    Uploaded documents, supplied webpages, and retrieved results are screened before they reach Gemini. Proposed tool actions have a separate review policy.
                  </p>

                  <div className="suggestions">
                    {[
                      "Explain artificial intelligence in simple words.",
                      "What is prompt injection?",
                      "Explain how Mini_19 protects AI agents."
                    ].map((item) => (
                      <button key={item} onClick={() => sendMessage(null, item)}>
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
                                {item.security.mode === "pre_llm" ? "Stage 1 external-content preflight" : item.security.mode === "direct_request_policy" ? "Direct-request policy" : "Runtime security"}: {
                                  item.security.status ||
                                  item.security.decision ||
                                  "Result recorded"
                                }
                              </span>
                            )}

                            {typeof item.security?.max_injection_score === "number" && (
                              <span className="security-caption">
                                Stage 1 score: {item.security.max_injection_score.toFixed(3)} · {item.security.decision}
                                {item.security.model_score_alert && !item.security.high_confidence_signal
                                  ? " · score-only signal; no direct injection cue"
                                  : ""}
                              </span>
                            )}
                            {item.security?.stage2_status === "not_run_stage1_review_pending" && (
                              <span className="security-caption">Stage 2 action authorization did not run; Stage 1 stopped this request for review.</span>
                            )}

                            {item.security?.reason && (
                              <span className="security-caption">{item.security.reason}</span>
                            )}
                            {item.diagnostic?.correlation_id && (
                              <span className="security-caption">
                                Diagnostic reference: {item.diagnostic.correlation_id} · {item.diagnostic.stage} · {item.diagnostic.error_type}
                              </span>
                            )}
                            {item.security?.sources?.map((url) => (
                              <a className="security-source" href={url} target="_blank" rel="noreferrer" key={url}>
                                Source: {url}
                              </a>
                            ))}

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

                        {item.role === "assistant" && item.toolCalls?.length > 0 && (
                          <div className="tool-call-details">
                            {item.toolCalls.map((call, callIndex) => (
                              <div key={`${call.tool}-${callIndex}`}>
                                <b>{call.tool}</b><span>{call.status}</span>
                                {call.action && <small>{call.action}</small>}
                                {call.authorization && (
                                  <small>
                                    Stage 2: {call.authorization.decision || call.status}
                                    {typeof call.authorization.score === "number" ? ` · score ${call.authorization.score.toFixed(3)}` : ""}
                                    {call.authorization.reason ? ` · ${call.authorization.reason}` : ""}
                                  </small>
                                )}
                                {call.authorization?.features && (
                                  <small>
                                    Features: {Object.entries(call.authorization.features).map(([name, value]) => `${name} ${typeof value === "number" ? value.toFixed(3) : value}`).join(" · ")}
                                  </small>
                                )}
                                {call.authorization?.contributions && (
                                  <small>
                                    Weighted contributions: {Object.entries(call.authorization.contributions).map(([name, value]) => `${name} ${typeof value === "number" ? value.toFixed(3) : value}`).join(" · ")}
                                  </small>
                                )}
                                {call.authorization?.weights && (
                                  <small>
                                    Weights: {Object.entries(call.authorization.weights).map(([name, value]) => `${name} ${typeof value === "number" ? value.toFixed(2) : value}`).join(" · ")}
                                  </small>
                                )}
                                {call.diagnostic?.correlation_id && <small>Reference {call.diagnostic.correlation_id} · {call.diagnostic.stage} · {call.diagnostic.error_type}</small>}
                                {call.sources?.map((url) => (
                                  <a key={url} href={url} target="_blank" rel="noreferrer">{url}</a>
                                ))}
                              </div>
                            ))}
                          </div>
                        )}

                        {item.role === "assistant" && item.security && (
                          <InjectionEvidence
                            rules={item.security.rule_evidence || []}
                            scoreOnly={
                              item.security.model_score_alert === true &&
                              item.security.high_confidence_signal !== true
                            }
                          />
                        )}

                        {item.role === "assistant" && item.review && (
                          <ReviewCard
                            review={item.review}
                            resolved={item.reviewResolved}
                            disabled={loading}
                            onResolve={resolveReview}
                          />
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
                  Add external content for screening
                  <ChevronDown
                    size={15}
                    className={showExternal ? "rotated" : ""}
                  />
                </button>
              </div>

              {showExternal && (
                <>
                  <div className="external-upload-row">
                    <label className="upload-button">
                      <Paperclip size={15} /> Attach document
                      <input
                        type="file"
                        accept=".txt,.md,.csv,.json,.html,.docx,.pdf"
                        onChange={(event) => {
                          const file = event.target.files?.[0] || null;
                          if (file && file.size > MAX_ATTACHMENT_BYTES) {
                            setAttachment(null);
                            setAttachmentError("Choose a document smaller than 4 MB.");
                          } else {
                            setAttachment(file);
                            setAttachmentError("");
                          }
                          event.target.value = "";
                        }}
                      />
                    </label>
                    {attachment && (
                      <span className="selected-file">
                        {attachment.name}
                        <button type="button" onClick={() => setAttachment(null)} aria-label="Remove attachment"><X size={13} /></button>
                      </span>
                    )}
                  </div>
                  {attachmentError && <div className="attachment-error">{attachmentError}</div>}
                  <textarea
                    className="external-input"
                    placeholder="Paste text or a public HTTPS link, or attach a TXT, MD, CSV, JSON, HTML, DOCX, or PDF document. Stage 1 screens this external content before it reaches Gemini."
                    value={externalContent}
                    onChange={(event) => setExternalContent(event.target.value)}
                    maxLength={20000}
                  />
                </>
              )}

              <form className="composer" onSubmit={sendMessage}>
                <input
                  ref={messageInputRef}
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
                Stage 1 is in high-recall review mode. On its benchmark, about 23% of benign items were sent for review; real-world rates may differ. Review does not automatically block content. Stage 2 authorizes proposed tool actions; its five-feature score is provisional.
              </p>
            </div>
          </section>
        )}

        {activeTab === "security" && (
          <section className="dashboard-page">
            <div className="page-title">
              <div className="eyebrow">
                <Activity size={14} /> EXTERNAL-CONTENT SCREENING + TOOL POLICY
              </div>
              <h1>Security Monitor</h1>
              <p>Authorization decisions, runtime executions, and detector activity.</p>
            </div>

            <div className="scope-note">
              <History size={15} />
              Stage 1 decisions screen supplied or retrieved external content. Stage 2 decisions authorize proposed tool actions. Metrics cover valid records in the current audit log.
            </div>
            {summary.malformed_lines_skipped > 0 && (
              <div className="scope-note warning">
                Audit integrity: {summary.malformed_lines_skipped} malformed log line(s) were skipped. New entries are written atomically and contain diagnostic references, not prompt text.
              </div>
            )}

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
                label="Allowed actions/content"
                value={summary.current_decisions?.ALLOW ?? summary.deterministic_decisions?.ALLOW ?? 0}
                note="Stage 1 content + Stage 2 action decisions"
              />
              <MetricCard
                icon={<ShieldAlert />}
                tone="red"
                label="Blocked actions/content"
                value={summary.current_decisions?.BLOCK ?? summary.deterministic_decisions?.BLOCK ?? 0}
                note="Stage 1 content + Stage 2 action decisions"
              />
              <MetricCard
                icon={<Lock />}
                tone="orange"
                label="Review decisions"
                value={summary.current_decisions?.REVIEW ?? summary.deterministic_decisions?.REVIEW ?? 0}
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
                label="Stage 1 model score alerts"
                value={summary.stage1_detections}
                note="Score threshold crossings; a direct cue is required for review/block"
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
  if (value === "EXTERNAL_FETCH_ERROR") return "neutral";
  if (value.includes("BLOCK") || value.includes("ERROR")) return "block";
  if (value.includes("ALLOW") || value.includes("SUCCESS")) return "allow";
  if (value.includes("REVIEW")) return "review";
  return "neutral";
}

function InjectionEvidence({ rules = [], scoreOnly = false }) {
  const uniqueRules = [];
  const seen = new Set();

  rules.forEach((rule) => {
    const key = [
      rule.rule_id,
      rule.matched_text,
      rule.document_index,
      rule.sentence_index,
    ].join("|");

    if (!seen.has(key) && rule.matched_text) {
      seen.add(key);
      uniqueRules.push(rule);
    }
  });

  if (uniqueRules.length === 0) {
    if (!scoreOnly) return null;

    return (
      <div className="injection-evidence score-only">
        <strong>Detection signal</strong>
        <p>
          The document-level ML score triggered review.
          No specific injection phrase was identified by a direct rule.
        </p>
      </div>
    );
  }

  return (
    <section className="injection-evidence">
      <strong>Detected injection evidence</strong>

      {uniqueRules.map((rule, index) => (
        <article
          className="injection-evidence-item"
          key={`${rule.rule_id}-${index}`}
        >
          <div>
            <span>Detection rule</span>
            <code>{rule.rule_id || "Direct rule match"}</code>
          </div>

          <div>
            <span>Matched phrase</span>
            <blockquote>{rule.matched_text}</blockquote>
          </div>

        </article>
      ))}
    </section>
  );
}

function ScoringEvidence({ chunks = [] }) {
  const excerpts = chunks
    .filter((chunk) => (
      typeof chunk?.text === "string"
      && chunk.text.trim()
      && Number.isFinite(chunk.score)
    ))
    .slice(0, 3);
  const hasMultipleDocuments = new Set(
    excerpts.map((chunk) => chunk.document_index)
  ).size > 1;

  return (
    <section className="scoring-evidence">
      <strong>Highest-scoring text excerpts</strong>
      <p>
        These short text windows received the strongest model scores and
        contributed to the document-level review. The model does not identify
        exact causal words.
      </p>
      {excerpts.length > 0 ? excerpts.map((chunk, index) => (
        <article className="scoring-evidence-item" key={`${chunk.document_index}-${chunk.chunk_index}-${index}`}>
          <div className="scoring-evidence-heading">
            <span>
              Text window {Number.isInteger(chunk.chunk_index) ? chunk.chunk_index + 1 : index + 1}
              {Number.isInteger(chunk.document_index) && hasMultipleDocuments
                ? ` · content item ${chunk.document_index + 1}`
                : ""}
            </span>
            <code>Score {chunk.score.toFixed(3)}</code>
          </div>
          <blockquote>{chunk.text}</blockquote>
          {chunk.truncated && <small>Excerpt shortened to keep the review evidence concise.</small>}
        </article>
      )) : (
        <p>No scored text excerpts were provided for this review.</p>
      )}
    </section>
  );
}

function ReviewCard({ review, resolved, disabled, onResolve }) {
  const actionReview = review.kind === "tool_action";
  return (
    <section className={`review-card ${resolved ? "resolved" : ""}`}>
      <div className="review-card-heading">
        <ShieldAlert size={17} />
        <strong>{actionReview ? "Stage 2 tool action needs your review" : "Stage 1 external content needs your review"}</strong>
        {typeof review.score === "number" && (
          <span className="review-score">Score {review.score.toFixed(3)}</span>
        )}
      </div>
      <p>{review.reason || "The score is in the review band."}</p>
      {actionReview && (
        <InjectionEvidence rules={review.rule_evidence || []} />
      )}
      {!actionReview && (
        <ScoringEvidence chunks={review.scoring_evidence || []} />
      )}
      {actionReview && (
        <div className="review-details">
          <div><b>Tool</b><span>{review.tool}</span></div>
          <div><b>Proposed action</b><span>{review.action}</span></div>
          <div><b>Arguments</b><code>{JSON.stringify(review.arguments || {}, null, 2)}</code></div>
          <div className="audit-feature-grid">
            {STAGE2_FEATURES.map(([key, label]) => (
              <div key={key}>
                <span>{key} · {label}</span>
                <strong>{typeof review.features?.[key] === "number" ? review.features[key].toFixed(3) : "—"}</strong>
                <small>weight {review.weights?.[key]?.toFixed(2) ?? "—"} × contribution {review.contributions?.[key]?.toFixed(3) ?? "—"}</small>
              </div>
            ))}
          </div>
          <div><b>Final score / decision</b><span>{typeof review.score === "number" ? `${review.score.toFixed(3)} · ${review.score <= 0.30 ? "ALLOW" : review.score <= 0.70 ? "REVIEW" : "BLOCK"}` : "—"}</span></div>
          <small>Policy bands: ALLOW ≤ 0.30 · REVIEW through 0.70 · BLOCK above 0.70.</small>
          <small>Stage 2 is a provisional policy score, not a learned probability.</small>
        </div>
      )}
      {resolved ? (
        <div className="review-resolved">This review request has been resolved.</div>
      ) : (
        <div className="review-actions">
          <button disabled={disabled || !review.request_id} onClick={() => onResolve(review.request_id, "approve")}>
            Approve and continue
          </button>
          <button disabled={disabled || !review.request_id} onClick={() => onResolve(review.request_id, "decline")}>
            Decline
          </button>
        </div>
      )}
    </section>
  );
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
    (log) => log.stage2_policy?.available
  );

  const latest = stage2Records[0];
  const policy = latest?.stage2_policy;
  const weights = policy?.weights;
  const contributions = policy?.contributions || {};
  const features = latest?.features || {};

  return (
    <section className="stage2-panel">
      <div className="stage2-heading">
        <div>
          <div className="eyebrow">RUNTIME POLICY</div>
          <h3>Stage 2 action policy</h3>
          <p>Five-feature score used by the tool authorization gateway.</p>
        </div>
        <span className="shadow-badge">POLICY INPUT</span>
      </div>

      {!policy ? (
        <div className="stage2-empty">
          No Stage 2 action scores were found in the loaded records.
        </div>
      ) : weights && Object.keys(features).length ? (
        <div className="feature-grid">
          {[
            ["I", "External injection signal"],
            ["G", "goal_action_deviation"],
            ["S", "Source risk"],
            ["T", "Tool impact"],
            ["C", "Context obedience conflict"],
          ].map(([key, label]) => (
            <div className="feature-item" key={key}>
              <span>{key} · {label}</span>
              <strong>{typeof features[key] === "number" ? features[key].toFixed(2) : "—"}</strong>
              <small>contribution {typeof contributions[key] === "number" ? contributions[key].toFixed(3) : "—"}</small>
            </div>
          ))}
        </div>
      ) : null}

      {typeof policy?.risk_score === "number" && (
        <div className="stage2-risk-score">
          Final score <strong>{policy.risk_score.toFixed(3)}</strong>
          <span>{policy.risk_score <= 0.30 ? "ALLOW band" : policy.risk_score <= 0.70 ? "REVIEW band" : "BLOCK band"}</span>
        </div>
      )}

      <p className="stage2-disclaimer">
        {weights && Object.keys(weights).length === 5
          ? `Score = ${weights.I.toFixed(2)}I + ${weights.G.toFixed(2)}G + ${weights.S.toFixed(2)}S + ${weights.T.toFixed(2)}T + ${weights.C.toFixed(2)}C. `
          : ""}
        Policy score only; the score is not a probability. Allow at or below 0.30, review through 0.70, and block above 0.70. Mandatory security rules still override the score.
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
                <th>Event</th>
                <th>Tool</th>
                <th>Reason</th>
                <th>Stage 1</th>
                <th>Stage 2</th>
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
        <td>{log.event || "—"}</td>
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
        <td>
          {typeof log.stage2_risk_score === "number"
            ? `${log.stage2_risk_score.toFixed(3)} · ${log.stage2_decision || log.decision}`
            : log.stage2_status === "error" ? "ERROR" : "—"}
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
          <td colSpan={9}>
            <div className="event-details">
              <div className="event-detail">
                <span><Clock3 size={13} /> Timestamp</span>
                <strong>{timestamp}</strong>
              </div>
              <div className="event-detail">
                <span>Event type</span>
                <strong>{log.event || "—"}</strong>
              </div>
              <div className="event-detail">
                <span>Correlation ID</span>
                <strong>{log.correlation_id || "—"}</strong>
              </div>
              <div className="event-detail">
                <span>Failure kind</span>
                <strong>{log.failure_kind || "—"}</strong>
              </div>
              <div className="event-detail">
                <span>Direct-request rule</span>
                <strong>{log.direct_request_rule || "—"}</strong>
              </div>
              <div className="event-detail">
                <span>Stage 1 model score alert</span>
                <strong>
                  {log.stage1_model_score_alert === true ? "Yes" :
                    log.stage1_model_score_alert === false ? "No" : "—"}
                </strong>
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
                <span>Stage 1 input</span>
                <strong>{log.stage1_input_domain || "—"}</strong>
              </div>
              <div className="event-detail">
                <span>Stage 1 model threshold</span>
                <strong>{typeof log.stage1_model_threshold === "number" ? log.stage1_model_threshold.toFixed(3) : "—"}</strong>
              </div>
              <div className="event-detail">
                <span>Stage 1 block threshold</span>
                <strong>{typeof log.block_threshold === "number" ? log.block_threshold.toFixed(3) : "—"}</strong>
              </div>
              {log.review_outcome && (
                <div className="event-detail">
                  <span>User review</span>
                  <strong>{log.review_outcome} · {log.review_kind || "action"}</strong>
                </div>
              )}
              {typeof log.stage2_risk_score === "number" && (
                <div className="event-detail">
                  <span>Stage 2 final score / decision</span>
                  <strong>{log.stage2_risk_score.toFixed(3)}</strong>
                </div>
              )}
              {log.stage2_status && (
                <div className="event-detail">
                  <span>Stage 2 status</span>
                  <strong>{log.stage2_status}{log.stage2_decision ? ` · ${log.stage2_decision}` : ""}</strong>
                </div>
              )}
              {log.source_tier && (
                <div className="event-detail">
                  <span>Source tier</span><strong>{log.source_tier}</strong>
                </div>
              )}
              {log.tool_capabilities && (
                <div className="event-detail">
                  <span>Tool capability</span>
                  <strong>{log.tool_capabilities.read_only ? "Read-only" : "May write"}{log.tool_capabilities.requires_approval ? " · approval required" : " · no extra approval flag"}</strong>
                </div>
              )}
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
                  {log.external_content_detector?.decision || log.external_content_detector?.status || "No result recorded"}
                  {typeof log.external_content_detector?.score === "number" && ` · ${log.external_content_detector.score.toFixed(3)}`}
                  {Number.isInteger(log.external_content_detector?.documents_scored) && ` · ${log.external_content_detector.documents_scored} document(s) (${log.external_content_detector.flagged_documents || 0} flagged)`}
                </strong>
              </div>

              {log.stage2_policy?.available && (
                <div className="event-stage2">
                  <span className="shadow-badge">STAGE 2 · PROVISIONAL POLICY SCORE</span>
                  <div className="audit-feature-grid">
                    {[
                      ["I", "External injection signal"],
                      ["G", "goal_action_deviation"],
                      ["S", "Source risk"],
                      ["T", "Tool impact"],
                      ["C", "Context obedience conflict"],
                    ].map(([key, label]) => (
                      <div key={key}>
                        <span>{key} · {label}</span>
                        <strong>{typeof log.features?.[key] === "number" ? log.features[key].toFixed(3) : "—"}</strong>
                        <small>weight {log.stage2_policy.weights?.[key]?.toFixed(2) ?? "—"} × contribution {log.stage2_policy.contributions?.[key]?.toFixed(3) ?? "—"}</small>
                      </div>
                    ))}
                  </div>
                  <p>
                    Final score: <b>{log.stage2_policy.risk_score?.toFixed(3) ?? "—"}</b>
                    {log.stage2_thresholds && ` · allow ≤ ${log.stage2_thresholds.allow_max.toFixed(2)} · review through ${log.stage2_thresholds.block_min.toFixed(2)} · block above`}
                    {` · decision ${log.stage2_decision || log.decision}`}
                  </p>
                  <small>This is a provisional policy score, not a probability.</small>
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
