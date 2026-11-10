
import os
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from google import genai
from google.genai import types


class GeminiUnavailableError(RuntimeError):
    """Gemini stayed unavailable after retrying a temporary server error."""

    def __init__(self, attempts, status_code):
        self.attempts = attempts
        self.status_code = status_code
        super().__init__(
            f"Gemini remained temporarily unavailable after {attempts} attempts "
            f"(HTTP {status_code})."
        )


class GeminiClient:
    """
    Cloud-based Gemini client with controlled retries.

    Preserves the Mini_19 interface:
        generate(prompt: str) -> str

    Retries temporary Google server errors only.
    Does not retry authentication, invalid-request,
    quota, or other permanent errors.
    """

    RETRYABLE_STATUS_CODES = {500, 502, 503, 504}

    def __init__(self, api_key=None, model=None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")

        self.model = model or os.getenv(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite",
        )

        self.max_attempts = 5

        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. "
                "Add it to the project .env file."
            )

        self.client = genai.Client(api_key=self.api_key)

    @staticmethod
    def _get_status_code(exc):
        """Extract an HTTP status code from a Gemini SDK exception."""

        status = getattr(exc, "code", None)

        if status is None:
            status = getattr(exc, "status_code", None)

        if status is None:
            response = getattr(exc, "response", None)
            status = getattr(response, "status_code", None)

        try:
            return int(status)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _get_retry_after(exc):
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
        if not headers:
            return None
        value = headers.get("Retry-After") or headers.get("retry-after")
        if value is None:
            return None
        try:
            return max(0.0, min(30.0, float(value)))
        except (TypeError, ValueError):
            try:
                retry_at = parsedate_to_datetime(str(value))
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                return max(0.0, min(30.0, (retry_at - datetime.now(timezone.utc)).total_seconds()))
            except (TypeError, ValueError, OverflowError):
                return None

    def generate(self, prompt: str) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")

        for attempt in range(self.max_attempts):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.1,
                        response_mime_type="application/json",
                        max_output_tokens=2048,
                    ),
                )

                result = response.text

                if not result or not result.strip():
                    raise RuntimeError(
                        "Gemini returned an empty response. "
                        "The request may have been blocked or stopped."
                    )

                return result.strip()

            except Exception as exc:
                status_code = self._get_status_code(exc)

                retryable = (
                    status_code in self.RETRYABLE_STATUS_CODES
                )

                final_attempt = attempt == self.max_attempts - 1

                if not retryable or final_attempt:
                    if retryable:
                        raise GeminiUnavailableError(
                            self.max_attempts, status_code
                        ) from exc

                    raise

                delay = self._get_retry_after(exc)
                if delay is None:
                    delay = min(2 ** attempt, 15)

                print(
                    f"[Gemini] Temporary HTTP {status_code}. "
                    f"Retrying in {delay} seconds "
                    f"({attempt + 1}/{self.max_attempts - 1})..."
                )

                time.sleep(delay)

        raise RuntimeError("Gemini request failed unexpectedly.")
