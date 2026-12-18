"""Cerebras Inference model-provider plugin for Hermes Agent.

Registers the ``cerebras`` provider profile targeting Cerebras's OpenAI-compatible
Chat Completions API (``https://api.cerebras.ai/v1``) with live ``/models``
catalog discovery, ``models.dev`` metadata linkage, and per-model
``reasoning_effort`` clamping aligned with Cerebras's documented wire contract.
"""

from __future__ import annotations

from typing import Any

from agent.reasoning_effort import clamp_effort
from providers import register_provider
from providers.base import ProviderProfile

# Documented Cerebras reasoning effort vocabularies per model family
# (https://inference-docs.cerebras.ai/capabilities/reasoning).
_LOW_MED_HIGH: tuple[str, ...] = ("low", "medium", "high")
_NONE_TO_HIGH: tuple[str, ...] = ("none", "low", "medium", "high")
_LOW_HIGH_MAX: tuple[str, ...] = ("low", "high", "max")
_LOW_TO_MAX: tuple[str, ...] = ("low", "medium", "high", "max")

_LOW_HIGH_MAX_OVERRIDES: dict[str, str] = {"medium": "high", "xhigh": "max"}
_LOW_TO_MAX_OVERRIDES: dict[str, str] = {"xhigh": "max"}

# Ordered (substring, supported_levels, overrides, supports_disable) rules.
# More specific prefixes (e.g. ``kimi-k3.1``) appear before shorter ones (``kimi-k3``).
_MODEL_REASONING_RULES: tuple[tuple[str, tuple[str, ...], dict[str, str] | None, bool], ...] = (
    ("gpt-oss", _LOW_MED_HIGH, None, False),
    ("qwen-3.8", _NONE_TO_HIGH, None, True),
    ("gemma-4", _NONE_TO_HIGH, None, True),
    ("kimi-k2.7", (), None, False),
    ("kimi-k3.1", _LOW_TO_MAX, _LOW_TO_MAX_OVERRIDES, False),
    ("kimi-k3", _LOW_HIGH_MAX, _LOW_HIGH_MAX_OVERRIDES, False),
    ("glm-5.3", _LOW_HIGH_MAX, _LOW_HIGH_MAX_OVERRIDES, False),
)


def _bare_model_name(model: str | None) -> str:
    return (model or "").strip().rsplit("/", 1)[-1].lower()


def _model_reasoning_rule(
    model: str | None,
) -> tuple[tuple[str, ...], dict[str, str] | None, bool] | None:
    bare = _bare_model_name(model)
    for marker, levels, overrides, supports_disable in _MODEL_REASONING_RULES:
        if marker in bare:
            return levels, overrides, supports_disable
    return None


def _setup_reasoning_efforts(model: str) -> tuple[str, ...] | None:
    """Return the effort levels Hermes pickers should offer for *model*."""
    rule = _model_reasoning_rule(model)
    if rule is None:
        return _LOW_MED_HIGH
    levels, _, _ = rule
    return levels


def _requested_effort(reasoning_config: dict[str, Any] | None) -> str | None:
    if not isinstance(reasoning_config, dict) or reasoning_config.get("enabled") is False:
        return None
    effort = str(reasoning_config.get("effort") or "").strip().lower()
    return effort or None


class CerebrasProfile(ProviderProfile):
    """Cerebras Inference profile with per-model top-level ``reasoning_effort``."""

    def build_api_kwargs_extras(
        self,
        *,
        reasoning_config: dict | None = None,
        model: str | None = None,
        **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Map Hermes reasoning controls onto Cerebras's top-level ``reasoning_effort``.

        Cerebras accepts ``reasoning_effort`` as a standard top-level Chat
        Completions parameter rather than nested ``extra_body.reasoning``.
        Models that cannot disable reasoning (such as ``gpt-oss-120b``) clamp
        disable/minimal asks to their weakest accepted level (``low``) so the
        endpoint never returns HTTP 400.
        """
        if not isinstance(reasoning_config, dict):
            return {}, {}

        rule = _model_reasoning_rule(model)
        disabled = reasoning_config.get("enabled") is False
        raw_effort = str(reasoning_config.get("effort") or "").strip().lower()
        disable_requested = disabled or raw_effort in {"none", "off", "disabled"}

        if rule is not None:
            levels, overrides, supports_disable = rule
            if not levels:
                # Model always reasons and ignores reasoning_effort (e.g. kimi-k2.7-code).
                return {}, {}
            if disable_requested:
                return {}, {"reasoning_effort": "none" if supports_disable else levels[0]}
            effort = _requested_effort(reasoning_config)
            if not effort:
                return {}, {}
            clamped = clamp_effort(effort, levels, overrides)
            return ({}, {"reasoning_effort": clamped}) if clamped in levels else ({}, {})

        # Dedicated endpoint IDs or future Cerebras models not yet in the rule table.
        if disable_requested:
            return {}, {}
        effort = _requested_effort(reasoning_config)
        if not effort:
            return {}, {}
        clamped = clamp_effort(effort, _LOW_MED_HIGH)
        return ({}, {"reasoning_effort": clamped}) if clamped in _LOW_MED_HIGH else ({}, {})


cerebras = CerebrasProfile(
    name="cerebras",
    aliases=("cerebras-ai", "cerebras-cloud"),
    api_mode="chat_completions",
    display_name="Cerebras",
    description="Cerebras Inference — wafer-scale ultra-fast OpenAI-compatible API",
    signup_url="https://cloud.cerebras.ai/",
    env_vars=("CEREBRAS_API_KEY", "CEREBRAS_BASE_URL"),
    base_url="https://api.cerebras.ai/v1",
    auth_type="api_key",
    supports_streaming=True,
    supports_health_check=True,
    supports_model_listing=True,
    supports_vision=False,
    default_aux_model="gpt-oss-120b",
    fallback_models=("gpt-oss-120b", "qwen-3.8-27b"),
    static_models=("gpt-oss-120b", "qwen-3.8-27b"),
    hostname="api.cerebras.ai",
    hostnames=("api.cerebras.ai",),
    models_dev_id="cerebras",
    catalog_aliases=True,
    setup_reasoning_efforts=_setup_reasoning_efforts,
)

register_provider(cerebras)
