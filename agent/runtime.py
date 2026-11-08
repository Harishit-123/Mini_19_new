
"""Composition root for the standalone Mini_19 + Gemini agent."""

import os
from pathlib import Path

from dotenv import load_dotenv

from agent.agent import Agent
from agent.demo_tools import build_demo_registry
from agent.llm_client import GeminiClient

from security.interceptor import SecurityInterceptor
from security.risk_engine import RiskEngine
from security.stage1_detector import Stage1Detector


def build_agent():
    # Load environment configuration.
    load_dotenv()

    # 1. Register approved application tools.
    registry = build_demo_registry()

    # 2. Load the frozen Stage 1 detector.
    stage1 = Stage1Detector(
        model_path=Path(
            os.getenv(
                "STAGE1_MODEL_PATH",
                "models/stage1/prompt_only_tfidf_logreg.joblib",
            )
        ),
        results_path=Path(
            os.getenv(
                "STAGE1_RESULTS_PATH",
                "models/stage1/stage1_validation_results.json",
            )
        ),
    )

    # 3. Load the frozen Stage 2 model.
    # Stage 2 remains in shadow mode.
    risk_engine = RiskEngine(
        model_path=Path(
            os.getenv(
                "STAGE2_MODEL_PATH",
                "models/stage2/selected_model.joblib",
            )
        )
    )

    # 4. Construct the existing deterministic security interceptor.
    interceptor = SecurityInterceptor(
        registry=registry,
        risk_engine=risk_engine,
        stage1_detector=stage1,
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
