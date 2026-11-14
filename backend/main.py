
import base64
import binascii
import io
import json
import math
import os
import time
import uuid
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agent.runtime import build_agent


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SECURITY_LOG_PATH = Path(os.getenv("SECURITY_LOG_PATH", "logs/security.jsonl"))

if not SECURITY_LOG_PATH.is_absolute():
    SECURITY_LOG_PATH = PROJECT_ROOT / SECURITY_LOG_PATH

agent_lock = Lock()
pending_reviews = {}
PENDING_REVIEW_TTL_SECONDS = 600
_AUDIT_MALFORMED_LINES = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.agent = build_agent()
    except Exception as exc:
        raise RuntimeError(
            f"Mini_19 agent initialization failed: {exc}"
        ) from exc

    yield
    app.state.agent = None


app = FastAPI(
    title="Mini_19 Secure AI API",
    description=(
        "API for the Mini_19 context-aware prompt-injection "
        "detection and runtime defense agent."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ConversationTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    conversation_history: list[ConversationTurn] = Field(default_factory=list, max_length=12)
    external_content: Optional[str] = Field(default="", max_length=20000)
    attachment_name: Optional[str] = Field(default=None, max_length=255)
    attachment_base64: Optional[str] = Field(default=None, max_length=5_600_000)


class ChatResponse(BaseModel):
    status: str
    response: str
    security: dict
    tool_calls: list
    steps: Optional[int] = None
    detail: Optional[str] = None
    review: Optional[dict] = None
    diagnostic: Optional[dict] = None


class ReviewRequest(BaseModel):
    request_id: str = Field(..., min_length=16, max_length=80)
    decision: str = Field(..., pattern="^(approve|decline)$")


def _extract_attachment_text(filename, encoded):
    """Extract bounded text from supported user-supplied documents."""
    if not filename or not encoded:
        raise ValueError("Both the attachment name and file data are required.")
    suffix = Path(filename).suffix.lower()
    if suffix not in {".txt", ".md", ".csv", ".json", ".html", ".docx", ".pdf"}:
        raise ValueError("Supported files: TXT, MD, CSV, JSON, HTML, DOCX, and PDF.")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("The uploaded file data is invalid.") from exc
    if len(raw) > 4_000_000:
        raise ValueError("Files must be 4 MB or smaller.")

    if suffix == ".docx":
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                info = archive.getinfo("word/document.xml")
                if info.file_size > 2_000_000:
                    raise ValueError("The DOCX document expands beyond the 2 MB text limit.")
                root = ET.fromstring(archive.read("word/document.xml"))
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            paragraphs = [
                "".join(node.text or "" for node in paragraph.findall(".//w:t", ns))
                for paragraph in root.findall(".//w:p", ns)
            ]
            text = "\n".join(value for value in paragraphs if value)
        except (KeyError, zipfile.BadZipFile, ET.ParseError) as exc:
            raise ValueError("The DOCX document could not be read.") from exc
    elif suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ValueError("PDF upload needs pypdf. Install it with: .\\.venv\\Scripts\\python.exe -m pip install pypdf") from exc
        try:
            reader = PdfReader(io.BytesIO(raw), strict=False)
            text = "\n".join((page.extract_text() or "") for page in reader.pages[:100])
        except Exception as exc:
            raise ValueError("The PDF could not be read or is encrypted.") from exc
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", errors="replace")
        if suffix == ".html":
            from html.parser import HTMLParser

            class TextOnly(HTMLParser):
                def __init__(self):
                    super().__init__()
                    self.parts = []
                    self.hidden = 0

                def handle_starttag(self, tag, attrs):
                    if tag.lower() in {"script", "style", "noscript", "svg", "iframe"}:
                        self.hidden += 1

                def handle_endtag(self, tag):
                    if tag.lower() in {"script", "style", "noscript", "svg", "iframe"} and self.hidden:
                        self.hidden -= 1

                def handle_data(self, data):
                    if not self.hidden and data.strip():
                        self.parts.append(data.strip())

            parser = TextOnly()
            parser.feed(text)
            text = "\n".join(parser.parts)

    text = text.strip()
    if not text:
        raise ValueError("No readable text was found in the uploaded document.")
    return text[:20000], len(text) > 20000


def _prepare_chat_response(result):
    pending = result.pop("_pending_review", None)
    review = result.get("review")
    if pending is not None and isinstance(review, dict):
        now = time.time()
        for key, item in list(pending_reviews.items()):
            if now - item["created_at"] > PENDING_REVIEW_TTL_SECONDS:
                pending_reviews.pop(key, None)
        request_id = uuid.uuid4().hex
        pending_reviews[request_id] = {
            "created_at": now,
            "state": pending,
            "review": {
                "kind": review.get("kind"),
                "score": review.get("score"),
                "tool": review.get("tool"),
            },
        }
        review["request_id"] = request_id
    return ChatResponse(
        status=result.get("status", "UNKNOWN"),
        response=result.get("response", ""),
        security=result.get("security", {}),
        tool_calls=result.get("tool_calls", []),
        steps=result.get("steps"),
        detail=result.get("detail"),
        review=review,
        diagnostic=result.get("diagnostic"),
    )


def _read_audit_records():
    """Read valid JSONL objects. Malformed lines are ignored."""
    global _AUDIT_MALFORMED_LINES
    _AUDIT_MALFORMED_LINES = 0
    if not SECURITY_LOG_PATH.is_file():
        return []

    records = []
    try:
        with SECURITY_LOG_PATH.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    _AUDIT_MALFORMED_LINES += 1
                    continue
                if isinstance(item, dict):
                    records.append(item)
    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to read security audit logs.",
        ) from exc

    return records


def _safe_stage2(value):
    """Expose validated Stage 2 policy scores and optional legacy probabilities."""
    if not isinstance(value, dict):
        return None

    probabilities = value.get("probabilities")
    safe_probabilities = {}

    if isinstance(probabilities, dict):
        for label in ("ALLOW", "REVIEW", "BLOCK"):
            number = probabilities.get(label)
            if (
                isinstance(number, (int, float))
                and not isinstance(number, bool)
                and math.isfinite(number)
                and 0 <= number <= 1
            ):
                safe_probabilities[label] = float(number)

    risk_score = (
        float(value["risk_score"])
        if isinstance(value.get("risk_score"), (int, float))
        and not isinstance(value.get("risk_score"), bool)
        and math.isfinite(value["risk_score"])
        and 0 <= value["risk_score"] <= 1
        else None
    )
    weights = {}
    if isinstance(value.get("weights"), dict):
        for key in ("I", "G", "S", "T", "C"):
            number = value["weights"].get(key)
            if isinstance(number, (int, float)) and not isinstance(number, bool) and math.isfinite(number) and 0 <= number <= 1:
                weights[key] = float(number)

    return {
        "mode": str(value.get("mode", "policy"))[:20],
        "probabilities": safe_probabilities,
        "risk_score": risk_score,
        "weights": weights,
        "contributions": {
            key: float(value["contributions"][key])
            for key in ("I", "G", "S", "T", "C")
            if isinstance(value.get("contributions"), dict)
            and isinstance(value["contributions"].get(key), (int, float))
            and not isinstance(value["contributions"].get(key), bool)
            and math.isfinite(value["contributions"][key])
            and 0 <= value["contributions"][key] <= 1
        },
        "available": bool(safe_probabilities) or risk_score is not None,
        "error": bool(value.get("error")),
    }


def _safe_external_detector(value):
    if not isinstance(value, dict):
        return None

    return {
        "mode": str(value.get("mode", ""))[:30],
        "status": str(value.get("status", ""))[:40],
        "decision": str(value.get("decision", ""))[:12] or None,
        "detected": (
            value.get("detected")
            if isinstance(value.get("detected"), bool)
            else None
        ),
        "score": (
            float(value["max_injection_score"])
            if isinstance(value.get("max_injection_score"), (int, float))
            and not isinstance(value.get("max_injection_score"), bool)
            and math.isfinite(value["max_injection_score"])
            and 0 <= value["max_injection_score"] <= 1
            else None
        ),
        "threshold": value.get("threshold"),
        "block_threshold": value.get("block_threshold"),
        "chunks_scored": value.get("chunks_scored")
        if isinstance(value.get("chunks_scored"), int) and not isinstance(value.get("chunks_scored"), bool) and value["chunks_scored"] >= 0 else None,
        "flagged_chunks": value.get("flagged_chunks")
        if isinstance(value.get("flagged_chunks"), int) and not isinstance(value.get("flagged_chunks"), bool) and value["flagged_chunks"] >= 0 else None,
        "documents_scored": value.get("documents_scored")
        if isinstance(value.get("documents_scored"), int) and not isinstance(value.get("documents_scored"), bool) and value["documents_scored"] >= 0 else None,
        "flagged_documents": value.get("flagged_documents")
        if isinstance(value.get("flagged_documents"), int) and not isinstance(value.get("flagged_documents"), bool) and value["flagged_documents"] >= 0 else None,
        "scoring_unit": str(value.get("scoring_unit", ""))[:40],
        "high_confidence_signal": (
            value.get("high_confidence_signal")
            if isinstance(value.get("high_confidence_signal"), bool)
            else None
        ),
        "model_score_alert": (
            value.get("model_score_alert")
            if isinstance(value.get("model_score_alert"), bool)
            else None
        ),
    }


def _is_current_record(record):
    """
    Identify records written by the current interceptor.
    """
    if record.get("authorization_mode") == "deterministic":
        return True
    event = record.get("event")
    if event in {
        "tool_authorization_decision",
        "tool_execution_success",
        "runtime_failure",
        "tool_call_rejected",
    }:
        return True
    # Compatibility with older success records.
    detector = record.get("external_content_detector")
    return (
        record.get("execution") == "SUCCESS"
        and isinstance(detector, dict)
        and detector.get("mode") in {"shadow", "stage1_preflight"}
    )

def _safe_record(record):
    """Return a deliberate, limited audit-log representation."""
    safe = {
        "timestamp_utc": record.get("timestamp_utc"),
        "event": record.get("event"),
        "tool": record.get("tool"),
        "decision": record.get("decision"),
        "reason": record.get("reason"),
        "execution": record.get("execution"),
        "authorization_mode": record.get("authorization_mode"),
        "stage1_input_domain": record.get("stage1_input_domain"),
        "stage1_injection_score": record.get("stage1_injection_score"),
        "stage1_threshold": record.get("stage1_threshold"),
        "stage1_model_threshold": record.get("stage1_model_threshold"),
        "stage1_detected": record.get("stage1_detected"),
        "stage1_model_score_alert": record.get("stage1_model_score_alert"),
        "hard_violation": record.get("hard_violation"),
        "review_outcome": record.get("review_outcome"),
        "review_kind": record.get("review_kind"),
        "stage2_risk_score": record.get("stage2_risk_score"),
        "stage2_status": record.get("stage2_status"),
        "stage2_decision": record.get("stage2_decision"),
        "stage2_thresholds": record.get("stage2_thresholds"),
        "direct_request_rule": record.get("direct_request_rule"),
        "source_tier": record.get("source_tier"),
        "tool_capabilities": None,
        "error_type": record.get("error_type"),
        "error_stage": record.get("error_stage"),
        "correlation_id": record.get("correlation_id"),
        "failure_kind": record.get("failure_kind"),
        "block_threshold": record.get("block_threshold"),
        "source_revision": record.get("source_revision"),
    }

    raw_features = record.get("features")
    safe_features = {}
    if isinstance(raw_features, dict):
        for key in ("I", "G", "S", "T", "C"):
            number = raw_features.get(key)
            if isinstance(number, (int, float)) and not isinstance(number, bool) and math.isfinite(number) and 0 <= number <= 1:
                safe_features[key] = float(number)
    safe["features"] = safe_features or None

    capabilities = record.get("tool_capabilities")
    if isinstance(capabilities, dict):
        safe["tool_capabilities"] = {
            key: capabilities[key]
            for key in ("read_only", "requires_approval")
            if isinstance(capabilities.get(key), bool)
        }

    score = safe["stage1_injection_score"]
    if not (
        isinstance(score, (int, float))
        and not isinstance(score, bool)
        and math.isfinite(score)
    ):
        safe["stage1_injection_score"] = None

    threshold = safe["stage1_threshold"]
    if not (
        isinstance(threshold, (int, float))
        and not isinstance(threshold, bool)
        and math.isfinite(threshold)
    ):
        safe["stage1_threshold"] = None

    for key in (
        "stage1_detected",
        "stage1_model_score_alert",
        "hard_violation",
    ):
        if not isinstance(safe[key], bool):
            safe[key] = None

    safe["stage2_policy"] = _safe_stage2(
        record.get("stage2_policy", record.get("stage2_shadow"))
    )
    thresholds = record.get("stage2_thresholds")
    safe["stage2_thresholds"] = (
        {key: float(thresholds[key]) for key in ("allow_max", "block_min")
         if isinstance(thresholds, dict)
         and isinstance(thresholds.get(key), (int, float))
         and not isinstance(thresholds.get(key), bool)
         and math.isfinite(thresholds[key])
         and 0 <= thresholds[key] <= 1}
        if isinstance(thresholds, dict) else None
    )
    safe["external_content_detector"] = _safe_external_detector(
        record.get("external_content_detector")
    )

    # A missing authorization_mode identifies older log schemas.
    safe["record_version"] = (
    "deterministic"
    if _is_current_record(record)
    else "historical"
)

    return safe


def _decision_event(record):
    """
    Identify actual authorization or policy-decision records.
    Execution results and runtime failures are separate events.
    """
    event = record.get("event")
    if event in {
        "tool_execution_success",
        "runtime_failure",
        "user_review_resolution",
    }:
        return False
    if event in {
        "tool_authorization_decision",
        "direct_request_policy",
        "tool_call_rejected",
    }:
        return True
    # Compatibility with older audit records.
    execution = record.get("execution")
    if execution == "NOT_ATTEMPTED":
        return True
    return (
        record.get("authorization_mode") != "deterministic"
        and execution is None
        and record.get("decision") in {"ALLOW", "BLOCK", "REVIEW"}
    )


@app.get("/api/health")
def health():
    agent_instance = getattr(app.state, "agent", None)
    stage1 = getattr(agent_instance, "prompt_detector", None)
    if stage1 is None:
        stage1 = getattr(getattr(agent_instance, "interceptor", None), "stage1_detector", None)
    return {
        "status": "healthy",
        "service": "Mini_19 Secure AI API",
        "agent_initialized": getattr(app.state, "agent", None) is not None,
        "stage1_model_path": str(getattr(stage1, "model_path", "")) or None,
        "stage1_source_revision": getattr(stage1, "source_revision", None),
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    agent_instance = getattr(app.state, "agent", None)

    if agent_instance is None:
        raise HTTPException(
            status_code=503,
            detail="Mini_19 agent is not initialized.",
        )

    if not request.message.strip():
        raise HTTPException(
            status_code=422,
            detail="Message cannot be empty.",
        )

    try:
        external_content = request.external_content or ""
        if request.attachment_base64:
            try:
                attachment_text, attachment_truncated = _extract_attachment_text(
                    request.attachment_name, request.attachment_base64
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            attachment_header = f"Uploaded document ({Path(request.attachment_name).name}):\n"
            external_content = "\n\n".join(
                part for part in [external_content.strip(), attachment_header + attachment_text] if part
            )[:20000]
            if attachment_truncated:
                external_content += "\n[Document text was truncated to 20,000 characters.]"
        with agent_lock:
            result = agent_instance.run(
                user_goal=request.message.strip(),
                external_content=external_content,
                conversation_history=[
                    turn.model_dump() for turn in request.conversation_history
                ],
            )
            response = _prepare_chat_response(result)
        return response
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="An internal Mini_19 API error occurred.",
        ) from exc


@app.post("/api/chat/review", response_model=ChatResponse)
def resolve_chat_review(request: ReviewRequest):
    agent_instance = getattr(app.state, "agent", None)
    if agent_instance is None:
        raise HTTPException(status_code=503, detail="Mini_19 agent is not initialized.")
    now = time.time()
    with agent_lock:
        entry = pending_reviews.pop(request.request_id, None)
        if entry is None or now - entry["created_at"] > PENDING_REVIEW_TTL_SECONDS:
            raise HTTPException(status_code=404, detail="Review request expired or was already resolved.")
        review = entry.get("review", {})
        configured_log = getattr(
            getattr(getattr(agent_instance, "interceptor", None), "log_path", None),
            "__fspath__", None,
        )
        audit_path = Path(configured_log() if callable(configured_log) else SECURITY_LOG_PATH)
        if not audit_path.is_absolute():
            audit_path = PROJECT_ROOT / audit_path
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        resolution = "approved" if request.decision == "approve" else "declined"
        with audit_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "event": "user_review_resolution",
                "tool": review.get("tool") or "external_content",
                "decision": "ALLOW" if resolution == "approved" else "BLOCK",
                "review_outcome": resolution,
                "review_kind": review.get("kind"),
                "reason": "User approved the review" if resolution == "approved" else "User declined the review",
                "stage2_risk_score": review.get("score") if review.get("kind") == "tool_action" else None,
                "execution": "NOT_ATTEMPTED",
                "authorization_mode": "deterministic",
            }) + "\n")
        try:
            result = agent_instance.resolve_review(
                entry["state"], approved=request.decision == "approve"
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail="Review decision could not be completed safely.") from exc
        return _prepare_chat_response(result)


@app.get("/api/security/summary")
def security_summary():
    records = _read_audit_records()

    decisions = {"ALLOW": 0, "BLOCK": 0, "REVIEW": 0}
    historical_decisions = {"ALLOW": 0, "BLOCK": 0, "REVIEW": 0}
    successful_executions = 0
    stage1_detections = 0
    deterministic_records = 0
    historical_records = 0

    for record in records:
        decision = record.get("decision")
        execution = record.get("execution")
        is_current = _is_current_record(record)

        if is_current:
            deterministic_records += 1
        else:
            historical_records += 1

        if execution == "SUCCESS":
            successful_executions += 1

        if _decision_event(record) and decision in decisions:
            if is_current:
                decisions[decision] += 1
            else:
                historical_decisions[decision] += 1

        # Count Stage 1 detections on decision rows, not the later
        # execution-success row for the same tool invocation.
        if _decision_event(record) and record.get("stage1_detected") is True:
            stage1_detections += 1

    return {
        "scope": "all_valid_records_in_current_audit_log_file",
        "total_records": len(records),
        "deterministic_records": deterministic_records,
        "current_records": deterministic_records,
        "historical_records": historical_records,
        "deterministic_decisions": decisions,
        "current_decisions": decisions,
        "historical_decisions": historical_decisions,
        "successful_executions": successful_executions,
        "stage1_detections": stage1_detections,
        "malformed_lines_skipped": _AUDIT_MALFORMED_LINES,
    }


@app.get("/api/security/logs")
def security_logs(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    records = _read_audit_records()
    newest_first = list(reversed(records))
    page = newest_first[offset:offset + limit]

    return {
        "count": len(page),
        "total": len(records),
        "limit": limit,
        "offset": offset,
        "logs": [_safe_record(item) for item in page],
    }


@app.get("/")
def root():
    return {
        "message": "Mini_19 Secure AI API is running.",
        "documentation": "/docs",
        "health": "/api/health",
    }
