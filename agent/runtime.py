
"""Composition root for the standalone Mini_19 + Gemini agent."""

import os

from dotenv import load_dotenv

from agent.agent import Agent
from agent.demo_tools import build_demo_registry
from agent.llm_client import GeminiClient

from security.interceptor import SecurityInterceptor
from security.risk_engine import RiskEngine
from security.external_content_detector import (
    PAIRED_MODEL_PATH,
    ExternalContentShadowDetector,
)
from security.stage1_detector import Stage1Detector


def build_agent():
    # Load environment configuration.
    load_dotenv()

    # 1. Register approved application tools.
    registry = build_demo_registry()

    # 2. Load the Stage 1 model for supplied and retrieved external content.
    stage1 = Stage1Detector()
    paired_stage1 = Stage1Detector(model_path=PAIRED_MODEL_PATH)
    external_detector = ExternalContentShadowDetector(
        model_path=stage1.model_path,
        detector=stage1,
        paired_detector=paired_stage1,
        log_path=os.getenv(
            "EXTERNAL_CONTENT_LOG_PATH",
            "logs/external_content_shadow.jsonl",
        ),
    )

    # 3. Use the transparent five-feature policy score. The old Stage 2
    # classifier was trained on synthetic scenario rows and is not used for
    # authorization until action-level labels are independently validated.
    risk_engine = RiskEngine()

    # 4. Construct the existing deterministic security interceptor.
    interceptor = SecurityInterceptor(
        registry=registry,
        risk_engine=risk_engine,
        stage1_detector=stage1,
        external_content_detector=external_detector,
        inspect_external_content=True,
        log_path=os.getenv(
            "SECURITY_LOG_PATH",
            "logs/security.jsonl",
        ),
    )

    # 5. Initialize the cloud-based Gemini client.
    client = GeminiClient(
        api_key=os.getenv("GEMINI_API_KEY"),
        model=os.getenv(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite",
        ),
    )

    # 6. Build the existing Mini_19 agent.
    return Agent(
        client=client,
        interceptor=interceptor,
        max_steps=int(
            os.getenv("AGENT_MAX_STEPS", "4")
        ),
    )
