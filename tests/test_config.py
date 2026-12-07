from sauda.config import GEMINI_BASE_URL, OLLAMA_BASE_URL, Settings


def make_settings(**overrides) -> Settings:
    # _env_file=None keeps a developer's local .env from leaking into tests.
    return Settings(_env_file=None, **overrides)


def test_defaults_point_agent_at_local_ollama():
    cfg = make_settings().llm("agent")
    assert cfg.base_url == OLLAMA_BASE_URL
    assert cfg.model == "qwen2.5:3b"
    assert cfg.api_key == "not-needed"


def test_gemini_roles_use_shared_key():
    cfg = make_settings(gemini_api_key="shared").llm("customer")
    assert cfg.base_url == GEMINI_BASE_URL
    assert cfg.api_key == "shared"


def test_role_specific_key_wins_over_shared_key():
    settings = make_settings(gemini_api_key="shared", judge_api_key="judge-only")
    assert settings.llm("judge").api_key == "judge-only"


def test_env_vars_override_defaults(monkeypatch):
    monkeypatch.setenv("AGENT_BASE_URL", "http://localhost:8000/v1")
    monkeypatch.setenv("AGENT_MODEL", "sauda-lora")
    cfg = make_settings().llm("agent")
    assert cfg.base_url == "http://localhost:8000/v1"
    assert cfg.model == "sauda-lora"
