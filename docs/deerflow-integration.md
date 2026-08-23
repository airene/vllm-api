# DeerFlow 对接说明

本服务通过 vLLM 提供 OpenAI Chat Completions 兼容接口：

- Base URL：`http://<服务器地址>:8000/v1`
- API：`/v1/chat/completions`
- 模型名：`local-chat`
- API Key：服务端当前不校验，可使用非空占位值 `EMPTY`

## 1. 服务端要求

DeerFlow 依赖工具调用。启动 vLLM 时，除现有的 Qwen3 reasoning parser 外，还需启用自动工具调用：

```text
--reasoning-parser qwen3
--enable-auto-tool-choice
--tool-call-parser hermes
```

修改启动参数后需要重启 vLLM。

## 2. DeerFlow 配置

在 DeerFlow 根目录的 `config.yaml` 中添加或替换一个 `models` 条目：

```yaml
models:
  - name: local-chat
    display_name: Qwen3 8B AWQ (vLLM)
    use: deerflow.models.vllm_provider:VllmChatModel
    model: local-chat
    api_key: $VLLM_API_KEY
    base_url: http://<服务器地址>:8000/v1
    request_timeout: 600.0
    max_retries: 2
    context_window: 32768
    max_tokens: 2048
    supports_thinking: true
    supports_vision: false
    when_thinking_enabled:
      extra_body:
        chat_template_kwargs:
          enable_thinking: true
```

在 DeerFlow 根目录的 `.env` 中设置：

```dotenv
VLLM_API_KEY=EMPTY
```

不要设置 `use_responses_api: true`，本服务使用的是 Chat Completions API。

## 3. 地址选择

- DeerFlow 与 vLLM 直接运行在同一台主机：使用 `http://127.0.0.1:8000/v1`。
- DeerFlow 运行在 Docker 中：不要使用 `127.0.0.1`，应填写 vLLM 主机的容器可达地址、内网 IP 或域名。
- DeerFlow 与 vLLM 位于不同服务器：确认网络和防火墙允许 DeerFlow 访问 TCP 8000 端口。

## 4. 验证

先确认模型列表可以访问：

```bash
curl -sS http://<服务器地址>:8000/v1/models
```

返回结果中应包含 `local-chat`。随后在 DeerFlow 中发起一个需要使用工具的任务，确认普通对话、thinking 切换和工具调用均能完成。

## 参考

- [DeerFlow 配置示例](https://github.com/bytedance/deer-flow/blob/main/config.example.yaml)
- [DeerFlow vLLM Provider](https://github.com/bytedance/deer-flow/blob/main/backend/packages/harness/deerflow/models/vllm_provider.py)
- [Qwen Function Calling](https://qwen.readthedocs.io/en/stable/framework/function_call.html)
