
import json
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agent.runtime import build_agent


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SECURITY_LOG_PATH = Path(os.getenv("SECURITY_LOG_PATH", "logs/security.jsonl"))

if not SECURITY_LOG_PATH.is_absolute():
    SECURITY_LOG_PATH = PROJECT_ROOT / SECURITY_LOG_PATH

agent_lock = Lock()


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


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    external_content: Optional[str] = Field(default="", max_length=20000)


class ChatResponse(BaseModel):
    status: str
    response: str
    security: dict
    tool_calls: list
    steps: Optional[int] = None
    detail: Optional[str] = None


def _read_audit_records():
    """Read valid JSONL objects. Malformed lines are ignored."""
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
    """Expose only validated Stage 2 shadow probabilities."""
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

    return {
        "mode": "shadow",
        "probabilities": safe_probabilities,
        "available": bool(safe_probabilities),
        "error": bool(value.get("error")),
    }


def _safe_external_detector(value):
    if not isinstance(value, dict):
        return None

    return {
        "mode": str(value.get("mode", ""))[:30],
        "status": str(value.get("status", ""))[:40],
        "detected": (
            value.get("detected")
            if isinstance(value.get("detected"), bool)
            else None
        ),
    }


def _is_current_record(record):
    """
    Identify records written by the current interceptor.

    Decision records carry authorization_mode=deterministic.
    Successful execution records may omit that field but carry
    the external-content detector's shadow-mode result.
    """
    if record.get("authorization_mode") == "deterministic":
        return True

    detector = record.get("external_content_detector")

    return (
        record.get("execution") == "SUCCESS"
        and isinstance(detector, dict)
        and detector.get("mode") == "shadow"
    )

def _safe_record(record):
    """Return a deliberate, limited audit-log representation."""
    safe = {
        "timestamp_utc": record.get("timestamp_utc"),
        "tool": record.get("tool"),
        "decision": record.get("decision"),
        "reason": record.get("reason"),
        "execution": record.get("execution"),
        "authorization_mode": record.get("authorization_mode"),
        "stage1_input_domain": record.get("stage1_input_domain"),
        "stage1_injection_score": record.get("stage1_injection_score"),
        "stage1_threshold": record.get("stage1_threshold"),
        "stage1_detected": record.get("stage1_detected"),
        "hard_violation": record.get("hard_violation"),
        "error_type": record.get("error_type"),
        "error_stage": record.get("error_stage"),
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
        "hard_violation",
    ):
        if not isinstance(safe[key], bool):
            safe[key] = None

    safe["stage2_shadow"] = _safe_stage2(record.get("stage2_shadow"))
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
    Current interceptor writes a NOT_ATTEMPTED row before execution.
    A later SUCCESS row is an execution event, not a second decision.
    """
    execution = record.get("execution")
    if execution == "NOT_ATTEMPTED":
        return True

    # Older records did not consistently include execution metadata.
    return (
        record.get("authorization_mode") != "deterministic"
        and execution is None
        and record.get("decision") in {"ALLOW", "BLOCK", "REVIEW"}
    )


@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "service": "Mini_19 Secure AI API",
        "agent_initialized": getattr(app.state, "agent", None) is not None,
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
        with agent_lock:
            result = agent_instance.run(
                user_goal=request.message.strip(),
                external_content=request.external_content or "",
            )

        return ChatResponse(
            status=result.get("status", "UNKNOWN"),
            response=result.get("response", ""),
            security=result.get("security", {}),
            tool_calls=result.get("tool_calls", []),
            steps=result.get("steps"),
            detail=result.get("detail"),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="An internal Mini_19 API error occurred.",
        ) from exc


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
        "historical_records": historical_records,
        "deterministic_decisions": decisions,
        "historical_decisions": historical_decisions,
        "successful_executions": successful_executions,
        "stage1_detections": stage1_detections,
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
