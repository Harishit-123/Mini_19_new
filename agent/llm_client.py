
import os
import time

from google import genai
from google.genai import types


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

        self.max_attempts = 3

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

                final_attempt = (
                    attempt == self.max_attempts - 1
                )

                if not retryable or final_attempt:
                    if retryable:
                        raise RuntimeError(
                            "Gemini remained temporarily unavailable "
                            f"after {self.max_attempts} attempts. "
                            f"Last HTTP status: {status_code}."
                        ) from exc

                    raise

                delay = 2 ** attempt

                print(
                    f"[Gemini] Temporary HTTP {status_code}. "
                    f"Retrying in {delay} seconds "
                    f"({attempt + 1}/{self.max_attempts - 1})..."
                )

                time.sleep(delay)

        raise RuntimeError("Gemini request failed unexpectedly.")
