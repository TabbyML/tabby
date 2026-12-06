# Inference.net

[Inference.net](https://inference.net/) provides serverless OpenAI-compatible inference for open-weights and frontier models, including DeepSeek V4.1 Flash, Kimi K3.1 Pro, and GLM-5.3.

## Chat Model

Inference.net provides an OpenAI-compatible chat completions API interface.

```toml title="~/.tabby/config.toml"
[model.chat.http]
kind = "openai/chat"
model_name = "deepseek-v4.1-flash-1017"
supported_models = ["deepseek-v4.1-flash-1017", "moonshotai/kimi-k3.1-pro", "glm-5.3"]
api_endpoint = "https://api.inference.net/v1"
api_key = "your-api-key"
```

## Completion Model

Inference.net does not offer Fill-in-the-Middle (FIM) completion endpoints through this API.

## Embeddings Model

Inference.net does not offer embeddings models through this API.

## Supported Models

For the full list of live model IDs and context windows, visit the [Inference.net Model Catalog](https://inference.net/models) or query `https://api.inference.net/v1/models`.
