"""Runtime configuration, loaded from environment variables and `.env`.

Every LLM role (agent, customer, teacher, judge) is described by an
OpenAI-compatible endpoint, so local Ollama, vLLM on Kaggle and Gemini are
interchangeable without code changes.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"

OLLAMA_BASE_URL = "http://localhost:11434/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

Role = Literal["agent", "customer", "teacher", "judge"]


class LLMConfig(BaseModel):
    """Connection details for one OpenAI-compatible model endpoint."""

    base_url: str
    model: str  # one name, or a comma-separated pool (spreads load over per-model quotas)
    api_key: str
    rpm: int = 0  # client-side requests-per-minute cap per model (0 = no cap)

    @property
    def models(self) -> list[str]:
        return [m.strip() for m in self.model.split(",") if m.strip()]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""

    agent_base_url: str = OLLAMA_BASE_URL
    agent_model: str = "qwen2.5:3b"
    agent_api_key: str = ""

    # Gemini free tier allows ~15 requests/minute per model; stay just under it.
    gemini_rpm: int = 13

    # Teacher and customer use the same two models in opposite order, so each episode
    # splits its calls across both per-model quotas (the limiter is shared per model).
    customer_base_url: str = GEMINI_BASE_URL
    customer_model: str = (
        "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3.1-flash-lite-preview,"
        "gemini-flash-lite-latest"
    )
    customer_api_key: str = ""

    teacher_base_url: str = GEMINI_BASE_URL
    teacher_model: str = "gemini-3.5-flash-lite,gemini-3.1-flash-lite"
    teacher_api_key: str = ""

    judge_base_url: str = GEMINI_BASE_URL
    judge_model: str = "gemini-3.1-flash-lite"
    judge_api_key: str = ""

    # Gradio demo: model names served on the agent endpoint (Ollama).
    demo_baseline_model: str = "qwen2.5:3b"
    demo_finetuned_model: str = "sauda"

    def llm(self, role: Role) -> LLMConfig:
        """Resolve the endpoint for a role, filling in the shared Gemini key if needed."""
        base_url = getattr(self, f"{role}_base_url")
        api_key = getattr(self, f"{role}_api_key")
        is_gemini = "generativelanguage" in base_url
        if not api_key:
            # Local servers (Ollama, vLLM) ignore the key but the client requires one.
            api_key = self.gemini_api_key if is_gemini else "not-needed"
        return LLMConfig(
            base_url=base_url,
            model=getattr(self, f"{role}_model"),
            api_key=api_key,
            rpm=self.gemini_rpm if is_gemini else 0,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
