# NVIDIA NIM

NVIDIA NIM (NVIDIA Inference Microservices) serves an LLM behind an
OpenAI-compatible HTTP endpoint. This agent's NIM preset uses:

- Endpoint: https://integrate.api.nvidia.com/v1
- Model: meta/llama-3.1-8b-instruct
- Auth: an NVIDIA API key in the NVIDIA_API_KEY (or NGC_API_KEY)
  environment variable, sent as a Bearer token.

Only the `/chat/completions` endpoint is used, so any OpenAI-compatible
endpoint works by overriding the base URL and model.
