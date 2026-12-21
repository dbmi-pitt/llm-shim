# llm-shim

`llm-shim` exposes an OpenAI-compatible API and routes requests to configured providers via [pydantic-ai](https://ai.pydantic.dev/).

## Endpoints

- `POST /v1/chat/completions`
- `POST /v1/embeddings`
- `GET /v1/models`
- `GET /healthz` and `GET /livez`

## Requirements

- Python `>=3.14`
- [uv](https://docs.astral.sh/uv/) (recommended)

## Quick Start (Local)

1. Install dependencies:

```bash
uv sync
```

2. Create config file in `data/`:

```bash
cp config.example.yaml data/config.yaml
```

3. Edit `data/config.yaml` with provider routes only. Provider secrets are
   environment-variable references; do not put key values in YAML.

4. Set the separate inbound-shim and upstream-provider credentials, then start
   the server:

```bash
export LLM_SHIM_API_KEYS='local:replace-with-a-long-random-secret'
export OPENAI_API_KEY='provider-secret-from-your-secret-store'
uv run main.py
```

5. Verify the authenticated API:

```bash
curl -s http://127.0.0.1:8000/v1/models \
  -H 'Authorization: Bearer replace-with-a-long-random-secret'
```

## Quick Start (Docker Compose)

```bash
docker compose up --build
```

`compose.yaml` mounts `./data` to `/config`, and the container reads config from `/config/config.yaml`.
It publishes only `127.0.0.1:8000` by default. Set `LLM_SHIM_API_KEYS` in the
shell or an orchestrator secret, never in the Compose file. For Bedrock with
static credentials, Compose also forwards `AWS_ACCESS_KEY_ID`,
`AWS_SECRET_ACCESS_KEY`, optional `AWS_SESSION_TOKEN`, and the AWS region from
the shell. For example:

```bash
export AWS_ACCESS_KEY_ID='...'
export AWS_SECRET_ACCESS_KEY='...'
export AWS_DEFAULT_REGION='us-west-2'
docker compose up --build
```

Prefer an EC2/ECS IAM role when possible. The AWS variables are optional, so
the AWS SDK can use its normal role-based credential provider chain instead.
The example Bedrock configuration uses that role-based default. If you use
static credentials, add the `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`
entries under that provider's `env` mapping.

## Security and deployment

Native startup binds `127.0.0.1`. An external bind (including `0.0.0.0`) must
set `security.expose_network: true` and have inbound keys loaded from
`LLM_SHIM_API_KEYS` (`name:key,name2:key`) or a mounted key file. Environment
settings override YAML (for example `LLM_SHIM_SERVER__HOST=127.0.0.1`).
Anonymous access is available only with the explicit
`security.allow_anonymous_loopback: true` development setting.

Every `/v1/*` request uses `Authorization: Bearer` authentication:

```bash
curl -s http://127.0.0.1:8000/v1/models \
  -H 'Authorization: Bearer replace-with-a-long-random-secret'
```

Existing unauthenticated clients must add that header. `/healthz` and `/livez`
are intentionally minimal and unauthenticated; restrict their proxy/load-
balancer reachability separately. Docs/OpenAPI are disabled by default.

For VPN or AWS, terminate TLS at a trusted proxy/ALB, allow only the proxy/ALB
to reach the task or instance security group, and keep shim authentication on.
Run the container with `server.host: 0.0.0.0` only with
`security.expose_network: true` and keys configured; Docker can still publish
only `127.0.0.1:8000`. Do not trust `X-Forwarded-*` headers unless a known
proxy is explicitly configured. Prefer EC2/ECS IAM roles for Bedrock.

## Configuration

Copy and edit [`config.example.yaml`](config.example.yaml); it is the canonical
complete configuration example. Keep it in `data/config.yaml`, which is
excluded from Docker builds and version control.

- `providers` defines route IDs, allowed model patterns, provider settings, and
  TEI endpoints.
- `environment` contains non-secret literal provider values, such as
  `AWS_DEFAULT_REGION: us-west-2`.
- `env` maps a provider variable to the name of a runtime variable that holds
  its secret, for example `OPENAI_API_KEY: OPENAI_API_KEY`.
- `security` controls incoming-client authentication and resource limits.
- `server.host` defaults to `127.0.0.1`. Use `0.0.0.0` only for a deliberately
  exposed container/proxy deployment with `security.expose_network: true`.

For Bedrock, prefer an EC2/ECS IAM role and retain only the non-secret region:

```yaml
bedrock:
  chat_models: ["us.anthropic.claude-*", "us.anthropic.claude-haiku-*"]
  embedding_models: ["amazon.titan-embed-text-*"]
  embedding_model_settings:
    dimensions: 512
  environment:
    AWS_DEFAULT_REGION: "us-west-2"
```

### Routing Rules

- Requests must send model as `provider:model` (example: `openai:gpt-4o-mini`).
- The `provider` must exist in `providers`.
- Chat models are validated against `chat_models`, and embeddings against `embedding_models`.
- Model patterns support exact values and wildcards (`*`) using shell-style matching.
- `backend: tei` providers support embeddings only and call the configured TEI HTTP endpoint directly.

## Minimal API Examples

Chat completion:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer replace-with-a-long-random-secret' \
  -d '{
    "model": "openai:gpt-4o-mini",
    "messages": [{"role": "user", "content": "Hello, world!"}]
  }'
```

```powershell
$body = @{
    model = "openai:gpt-4o-mini"
    messages = @(
        @{
            role = "user"
            content = "Hello, world!"
        }
    )
} | ConvertTo-Json -Depth 10

Invoke-RestMethod `
    -Uri "http://localhost:8000/v1/chat/completions" `
    -Method Post `
    -ContentType "application/json" `
    -Headers @{ Authorization = "Bearer replace-with-a-long-random-secret" } `
    -Body $body
```

Embeddings:

```bash
curl -s http://localhost:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer replace-with-a-long-random-secret' \
  -d '{
    "model": "openai:text-embedding-3-small",
    "input": "Hello, world!"
  }'
```

```powershell
$body = @{
    model = "openai:text-embedding-3-small"
    input = "Hello, world!"
} | ConvertTo-Json -Depth 10

Invoke-RestMethod `
    -Uri "http://localhost:8000/v1/embeddings" `
    -Method Post `
    -ContentType "application/json" `
    -Headers @{ Authorization = "Bearer replace-with-a-long-random-secret" } `
    -Body $body
```

TEI-backed embeddings through the shim:

```bash
curl -s http://localhost:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer replace-with-a-long-random-secret' \
  -d '{
    "model": "tei-qwen:Qwen/Qwen3-Embedding-0.6B",
    "input": [
      "What is the capital of China?",
      "Explain gravity"
    ]
  }'
```

List configured models:

```bash
curl -s http://localhost:8000/v1/models \
  -H 'Authorization: Bearer replace-with-a-long-random-secret'
```

## External References

- OpenAI API format: [Chat Completions](https://platform.openai.com/docs/api-reference/chat/create), [Embeddings](https://platform.openai.com/docs/api-reference/embeddings/create), [Models](https://platform.openai.com/docs/api-reference/models/list)
- pydantic-ai providers and model naming: [docs](https://ai.pydantic.dev/models/)

This project is a thin shim that routes OpenAI-compatible requests to pydantic-ai providers. Those docs will serve you better on how to make requests and configure providers.

## DeepInfra and OpenAI-compatible endpoints

Create a DeepInfra account, enable API access and obtain an API key from the
[DeepInfra dashboard](https://deepinfra.com/). Supply it as `DEEPINFRA_API_KEY`
through your secret store or shell; use a separate `LLM_SHIM_API_KEYS` value for
clients authenticating to the shim. Compose passes both values into the container.
Copy the `deepinfra` entry from `config.example.yaml` into your configuration.
The `openai_compatible.base_url` and `api_key_env` are administrator-controlled;
clients cannot select an endpoint or credential. The credential reference names
an environment variable, not a literal secret. An empty or missing value fails
closed. Any OpenAI-compatible service can use this backend with its own provider
name, endpoint, key reference and allowlisted models.

For a shim listening at `localhost:8000` (set `SHIM_KEY` to the inbound key):

```sh
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $SHIM_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"deepinfra:meta-models/Muse-Glimmer-30B","messages":[{"role":"user","content":"Say hello"}]}'
curl http://localhost:8000/v1/embeddings \
  -H "Authorization: Bearer $SHIM_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"deepinfra:Qwen/Qwen3-Embedding-0.6B","input":["alpha","beta"],"dimensions":1024}'
```

Using the OpenAI Python SDK:

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key=os.environ["SHIM_KEY"])
chat = client.chat.completions.create(
    model="deepinfra:meta-models/Muse-Glimmer-1.5-30B",
    messages=[{"role": "user", "content": "Say hello"}],
)
vectors = client.embeddings.create(
    model="deepinfra:Qwen/Qwen3-Embedding-0.6B", input=["alpha", "beta"], dimensions=1024
)
print(chat.choices[0].message.content, len(vectors.data[0].embedding))
```

For reproducibility, record the provider, model, requested dimensions, input
formatting, and deployment settings. The backend sends inputs as supplied and
does not add Qwen instructions or normalize vectors. The example TEI configuration
adds a query instruction to **every** input; use separate appropriate query and
document formatting for retrieval. DeepInfra's exact normalization, truncation,
and support for non-default dimensions are not established here. The shim checks
the returned dimensions when requested and fails if they differ; provider-specific
truncation settings are not supported. Do not assume vectors from TEI and
DeepInfra are interchangeable, even for identically named models.

Chat messages are currently flattened into one user prompt, so system and
assistant roles are not preserved upstream. Streaming, native tool calling,
structured output and multimodal input are not supported by the shim, including
when an upstream model supports them. The compatibility backend passes only
supported text generation settings and does not support arbitrary extra headers
or bodies.

Live tests incur API charges and are disabled by default. With synthetic inputs,
run them only after approving the expense: set `DEEPINFRA_API_KEY` and
`LLM_SHIM_LIVE_DEEPINFRA=1`, then run
`uv run --locked pytest tests/services/test_deepinfra_live.py`. Availability and
output stability depend on the provider.
