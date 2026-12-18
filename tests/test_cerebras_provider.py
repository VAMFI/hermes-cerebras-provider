"""Offline unit tests for the VAMFI Cerebras model-provider plugin."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

PLUGIN_DIR = Path(__file__).resolve().parent.parent


def _load_plugin():
    spec = importlib.util.spec_from_file_location("cerebras_provider_test_mod", PLUGIN_DIR / "__init__.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_profile_registration_and_metadata():
    mod = _load_plugin()
    profile = mod.cerebras

    assert profile.name == "cerebras"
    assert "cerebras-ai" in profile.aliases
    assert profile.api_mode == "chat_completions"
    assert profile.auth_type == "api_key"
    assert profile.base_url == "https://api.cerebras.ai/v1"
    assert profile.env_vars == ("CEREBRAS_API_KEY", "CEREBRAS_BASE_URL")
    assert profile.supports_streaming is True
    assert profile.supports_model_listing is True
    assert profile.supports_health_check is True
    assert profile.hostname == "api.cerebras.ai"
    assert profile.hostnames == ("api.cerebras.ai",)
    assert profile.models_dev_id == "cerebras"
    assert "gpt-oss-120b" in profile.fallback_models
    assert "gpt-oss-120b" in profile.static_models


@pytest.mark.parametrize(
    ("model", "reasoning_config", "expected_kwargs"),
    [
        # gpt-oss-120b: always enables reasoning, supports low/medium/high (none not supported)
        ("gpt-oss-120b", None, {}),
        ("gpt-oss-120b", {}, {}),
        ("gpt-oss-120b", {"enabled": True, "effort": "low"}, {"reasoning_effort": "low"}),
        ("gpt-oss-120b", {"enabled": True, "effort": "medium"}, {"reasoning_effort": "medium"}),
        ("gpt-oss-120b", {"enabled": True, "effort": "high"}, {"reasoning_effort": "high"}),
        ("gpt-oss-120b", {"enabled": True, "effort": "xhigh"}, {"reasoning_effort": "high"}),
        ("gpt-oss-120b", {"enabled": True, "effort": "max"}, {"reasoning_effort": "high"}),
        ("gpt-oss-120b", {"enabled": True, "effort": "minimal"}, {"reasoning_effort": "low"}),
        ("gpt-oss-120b", {"enabled": True, "effort": "none"}, {"reasoning_effort": "low"}),
        ("gpt-oss-120b", {"enabled": False}, {"reasoning_effort": "low"}),
        # qwen-3.8-27b: supports none/low/medium/high
        ("qwen-3.8-27b", {"enabled": False}, {"reasoning_effort": "none"}),
        ("qwen-3.8-27b", {"enabled": True, "effort": "none"}, {"reasoning_effort": "none"}),
        ("qwen-3.8-27b", {"enabled": True, "effort": "low"}, {"reasoning_effort": "low"}),
        ("qwen-3.8-27b", {"enabled": True, "effort": "xhigh"}, {"reasoning_effort": "high"}),
        # kimi-k3 and zai-glm-5.3-flash: low/high/max (medium -> high, xhigh -> max)
        ("kimi-k3", {"enabled": True, "effort": "medium"}, {"reasoning_effort": "high"}),
        ("kimi-k3", {"enabled": True, "effort": "xhigh"}, {"reasoning_effort": "max"}),
        ("kimi-k3", {"enabled": False}, {"reasoning_effort": "low"}),
        ("zai-glm-5.3-flash", {"enabled": True, "effort": "medium"}, {"reasoning_effort": "high"}),
        # kimi-k3.1-pro: low/medium/high/max
        ("kimi-k3.1-pro", {"enabled": True, "effort": "medium"}, {"reasoning_effort": "medium"}),
        ("kimi-k3.1-pro", {"enabled": True, "effort": "xhigh"}, {"reasoning_effort": "max"}),
        # kimi-k2.7-code: reasoning always on, effort omitted
        ("kimi-k2.7-code", {"enabled": True, "effort": "high"}, {}),
        ("kimi-k2.7-code", {"enabled": False}, {}),
        # Unknown / dedicated endpoint IDs
        ("custom-endpoint-123", {"enabled": True, "effort": "low"}, {"reasoning_effort": "low"}),
        ("custom-endpoint-123", {"enabled": False}, {}),
    ],
)
def test_reasoning_effort_mapping(model, reasoning_config, expected_kwargs):
    mod = _load_plugin()
    extra_body, top_kwargs = mod.cerebras.build_api_kwargs_extras(
        reasoning_config=reasoning_config,
        model=model,
    )
    assert extra_body == {}
    assert top_kwargs == expected_kwargs


def test_setup_reasoning_efforts():
    mod = _load_plugin()
    fn = mod.cerebras.setup_reasoning_efforts
    assert fn is not None
    assert fn("gpt-oss-120b") == ("low", "medium", "high")
    assert fn("qwen-3.8-27b") == ("none", "low", "medium", "high")
    assert fn("kimi-k3") == ("low", "high", "max")
    assert fn("kimi-k3.1-pro") == ("low", "medium", "high", "max")
    assert fn("kimi-k2.7-code") == ()
    assert fn("dedicated-endpoint-xyz") == ("low", "medium", "high")
