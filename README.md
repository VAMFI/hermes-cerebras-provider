# Cerebras Model Provider Plugin for Hermes Agent

Community **Cerebras Inference** model-provider plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent), built and maintained by **[VAMFI Inc.](https://github.com/VAMFI)**.

Connects Hermes Agent directly to Cerebras's wafer-scale OpenAI-compatible Chat Completions endpoint (`https://api.cerebras.ai/v1`) with native credential pooling (`hermes auth add cerebras`), live `/v1/models` catalog discovery, `models.dev` pricing/context metadata, streaming, tool calling, structured outputs, and per-model `reasoning_effort` clamping.

> **Community plugin:** This plugin is an independent open-source contribution by VAMFI Inc. and is not officially affiliated with or endorsed by Cerebras Systems.

---

## Features

- **Native provider registration:** `provider: cerebras` (aliases: `cerebras-ai`, `cerebras-cloud`)
- **Secure credential management & pooling:** Uses `CEREBRAS_API_KEY` via `hermes auth add cerebras` (plus optional `CEREBRAS_BASE_URL` override for dedicated endpoints/proxies)
- **Per-model `reasoning_effort` mapping:** Sends top-level `reasoning_effort` aligned with [Cerebras's documented reasoning contract](https://inference-docs.cerebras.ai/capabilities/reasoning):
  - `gpt-oss-120b`: `low`, `medium`, `high` (clamps `none`/`minimal` to `low`, `xhigh`/`max` to `high` to prevent HTTP 400s)
  - `qwen-3.8-27b`, `gemma-4-31b`: `none`, `low`, `medium`, `high`
  - `kimi-k3`, `zai-glm-5.3-flash`: `low`, `high`, `max`
  - `kimi-k3.1-pro`: `low`, `medium`, `high`, `max`
  - `kimi-k2.7-code`: omits `reasoning_effort` (always on)
- **Live catalog & metadata:** Discovers available models from `GET /v1/models`, links `models_dev_id: cerebras` for context windows and token cost estimates, and provides curated fallbacks (`gpt-oss-120b`, `qwen-3.8-27b`)
- **Zero extra Python dependencies:** Uses only Hermes Agent's public plugin surfaces (`providers`, `providers.base`, `agent.reasoning_effort.clamp_effort`)

---

## Installation

### From the Hermes Plugin Catalog (recommended once admitted)

```bash
hermes plugins install cerebras-provider --enable
```

### Direct from GitHub

```bash
hermes plugins install VAMFI/hermes-cerebras-provider --enable
```

---

## Configuration

### 1. Add your Cerebras API key securely

Get a key from [cloud.cerebras.ai](https://cloud.cerebras.ai/), then add it using Hermes's credential manager (never paste secrets in chat or commit them to config files):

```bash
hermes auth add cerebras
```

*(For a specific profile, pass `-p <profile>`, e.g. `hermes -p aru auth add cerebras`.)*

### 2. Select Cerebras and a model

Interactive picker:

```bash
hermes model
```

Or in your profile's `config.yaml`:

```yaml
model:
  provider: cerebras
  default: gpt-oss-120b
  base_url: https://api.cerebras.ai/v1
  api_mode: chat_completions
  streaming: true

agent:
  reasoning_effort: low
```

### Optional: Custom / Dedicated Endpoint URL

Set `CEREBRAS_BASE_URL` in your profile's `.env` or override `model.base_url` in `config.yaml`.

---

## Network & Credential Disclosure

This is a **model-provider** plugin. When active, Hermes Agent sends conversation prompts, tool schemas, and `CEREBRAS_API_KEY` as a Bearer token to `https://api.cerebras.ai/v1` (or `CEREBRAS_BASE_URL` if configured), and performs `GET /models` catalog/health probes with the same key. The plugin performs no telemetry, makes no requests to any third-party endpoint, and adds no runtime dependencies.

---

## Development & Testing

```bash
# Run offline unit tests
pytest tests/

# Validate against Hermes Agent's catalog validator
hermes plugins validate . --install-deps
```

---

## License

MIT License — Copyright (c) 2026 VAMFI Inc.
