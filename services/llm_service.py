"""Optional LLM synthesis client with transparent NLP fallback support."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Optional

import requests


class LLMService:
    """Lightweight optional LLM wrapper supporting OpenAI-compatible or Gemini APIs.

    If no API key is configured, `is_configured()` returns False and callers
    use LitLens's deterministic local NLP pipeline.
    """

    def __init__(self, timeout: int = 30) -> None:
        self.timeout = timeout
        self.openai_key = os.getenv("LLM_API_KEY", "").strip()
        self.openai_base = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.openai_model = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
        self.gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

    def is_configured(self) -> bool:
        """Return True if an optional LLM API key is configured via environment variables."""
        return bool(self.openai_key or self.gemini_key)

    def provider_label(self) -> str:
        """Return human-readable active LLM provider or NLP fallback indicator."""
        if self.openai_key:
            return f"OpenAI-compatible ({self.openai_model})"
        if self.gemini_key:
            return f"Google Gemini ({self.gemini_model})"
        return "Local NLP Fallback (TF-IDF / Cosine Similarity / Extractive Rules)"

    @staticmethod
    def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
        cleaned = (text or "").strip()
        if not cleaned:
            return None
        fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
        if fenced:
            cleaned = fenced.group(1)
        try:
            parsed = json.loads(cleaned)
            return parsed if isinstance(parsed, dict) else None
        except ValueError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end > start:
                try:
                    parsed = json.loads(cleaned[start : end + 1])
                    return parsed if isinstance(parsed, dict) else None
                except ValueError:
                    return None
        return None

    def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> Optional[str]:
        """Generate prose from configured LLM, returning None on unavailability or error."""
        if not self.is_configured():
            return None

        if self.openai_key:
            try:
                resp = requests.post(
                    f"{self.openai_base}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.openai_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.openai_model,
                        "temperature": temperature,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                    timeout=self.timeout,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    choices = data.get("choices") or []
                    if choices:
                        return (choices[0].get("message") or {}).get("content", "").strip() or None
            except requests.RequestException:
                return None

        if self.gemini_key:
            try:
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{self.gemini_model}:generateContent"
                )
                resp = requests.post(
                    url,
                    params={"key": self.gemini_key},
                    headers={"Content-Type": "application/json"},
                    json={
                        "systemInstruction": {"parts": [{"text": system_prompt}]},
                        "contents": [{"parts": [{"text": user_prompt}]}],
                        "generationConfig": {"temperature": temperature},
                    },
                    timeout=self.timeout,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    candidates = data.get("candidates") or []
                    if candidates:
                        parts = (candidates[0].get("content") or {}).get("parts") or []
                        if parts:
                            return (parts[0].get("text") or "").strip() or None
            except requests.RequestException:
                return None

        return None

    def generate_json(
        self, system_prompt: str, user_prompt: str, temperature: float = 0.15
    ) -> Optional[Dict[str, Any]]:
        """Generate structured JSON from configured LLM, returning None if unavailable."""
        text = self.generate_text(
            system_prompt=f"{system_prompt}\nRespond strictly with valid JSON only.",
            user_prompt=user_prompt,
            temperature=temperature,
        )
        if not text:
            return None
        return self._extract_json_block(text)
