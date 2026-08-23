# vLLM API

使用一张 Tesla T4 16GB 在 Debian 13 上部署 `Qwen/Qwen3-8B-AWQ`，直接使用
vLLM 自带的 OpenAI-compatible API，不增加外层 FastAPI。

## 已锁定的边界

- 模型：ModelScope 官方 `Qwen/Qwen3-8B-AWQ`，AWQ INT4，仓库约 6.11GB。
- API：vLLM 的 `/v1/chat/completions`。
- 模型别名：`local-chat`，以后替换权重时客户端无需修改。
- 思考模式：每个请求通过 `chat_template_kwargs.enable_thinking` 开关。
- 上下文长度：32768 tokens，用于验证长上下文 API 接入；相比 8192 会占用更多 KV cache。
- Python：3.12，由 uv 管理。
- 推理栈：vLLM 0.19.1、PyTorch 2.10.0、CUDA 12.8 runtime。
- 量化 kernel：`awq_marlin`，使用适配 T4 的 Marlin kernel 加速 AWQ INT4。
- Attention 后端：`TRITON_ATTN`，兼容 T4，且不要求服务器安装完整 CUDA Toolkit。
- Python 包：通过中科大 PyPI 镜像安装。
- 模型：只从 ModelScope 下载到服务器本地，不提交到 Git。

## 服务器准备

建议至少预留 25GB 磁盘和 16GB 系统内存；32GB 系统内存更稳妥。服务器需要已
安装可用的 NVIDIA 驱动，但使用预编译 vLLM wheel 时通常不需要单独安装完整 CUDA
Toolkit。

安装 uv、拉取代码后先执行：

```bash
./scripts/check-server.sh
uv sync --extra server --locked
```

检查脚本会显示 GPU、驱动、内存和磁盘信息。项目将 vLLM 固定为 Linux x86_64
服务器依赖，因此开发机执行普通 `uv sync` 不会安装 vLLM。当前服务器的
`575.57.08` 驱动可运行锁定的 CUDA 12.8 runtime；不要直接把 vLLM 升到 0.20.0
或更高版本，因为这些版本会通过 PyTorch 2.11 带入 CUDA 13，CUDA 13 在 Linux
上要求至少 580 系列驱动。`pyproject.toml` 使用 `vllm==0.19.1` 精确锁定版本，
`.github/dependabot.yml` 也会忽略 vLLM 自动升级；以后升级时需要一起复核驱动、
PyTorch/CUDA 依赖和锁文件。

如需调整默认配置：

```bash
cp config/server.env.example config/server.env
```

`config/server.env` 是服务器本地配置，已被 Git 忽略。

## 下载模型

以下命令只在服务器执行：

```bash
./scripts/download-model.sh
```

默认下载到 `models/Qwen3-8B-AWQ`。脚本使用 ModelScope CLI，不访问 Hugging Face。
ModelScope 支持断点续传，重复执行会检查并补齐文件。

## 启动 vLLM

```bash
./scripts/serve.sh
```

默认地址：

```text
http://0.0.0.0:8000
OpenAI base URL: http://127.0.0.1:8000/v1
served model: local-chat
```

启动脚本明确使用本地模型目录，并设置离线环境变量，避免运行时意外访问
Hugging Face。关键参数为：

```text
--quantization awq_marlin
--dtype half
--attention-backend TRITON_ATTN
--reasoning-parser qwen3
--enable-auto-tool-choice
--tool-call-parser hermes
--max-model-len 32768
--gpu-memory-utilization 0.90
--max-num-seqs 4
```

T4 的计算能力为 7.5，不能使用要求计算能力至少为 8.0 的 FlashAttention 2。vLLM
自动选择 FlashInfer 时，某些 attention 形状会尝试通过 `nvcc` 即时编译。本项目
固定使用支持 T4 的 Triton attention，避免依赖服务器上的完整 CUDA Toolkit。
模型的 AWQ 配置为 INT4、group size 128、zero point，满足 AWQ Marlin 的转换条件。

接入调试期间可在 `config/server.env` 中启用完整 API 响应日志：

```dotenv
VLLM_DEBUG_LOG_API_SERVER_RESPONSE=true
```

重启后，非流式响应会以 `response_body={...}` 输出到启动终端；流式响应会输出
各个 SSE 响应片段。响应可能包含用户输入、推理过程和模型输出，不应在生产环境启用。

## 调用 API

非思考模式：

```bash
uv run --frozen vllm-api-chat \
  --no-thinking \
  "解释一下 vLLM 的 continuous batching"
```

思考模式：

```bash
uv run --frozen vllm-api-chat \
  --thinking \
  --stream \
  "分析 continuous batching 对吞吐量和首 token 延迟的影响"
```

原始 JSON 请求中的开关位于：

```json
{
  "model": "local-chat",
  "messages": [{"role": "user", "content": "你好"}],
  "chat_template_kwargs": {
    "enable_thinking": false
  }
}
```

使用 OpenAI Python SDK 时，vLLM 扩展字段通过 `extra_body` 发送：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
response = client.chat.completions.create(
    model="local-chat",
    messages=[{"role": "user", "content": "你好"}],
    extra_body={
        "top_k": 20,
        "chat_template_kwargs": {"enable_thinking": False},
    },
)
print(response.choices[0].message.content)
```

当前 vLLM 在思考模式下把推理过程放在 `message.reasoning`，最终答案仍放在
`message.content`。

## 验证

服务启动后运行非思考冒烟测试：

```bash
./scripts/smoke-test.sh
```

同时验证思考模式：

```bash
RUN_THINKING_SMOKE=1 ./scripts/smoke-test.sh
```

不需要 GPU 和模型的本地检查：

```bash
uv sync --locked
uv run --frozen pytest
uv run --frozen ruff check .
uv run --frozen ruff format --check .
bash -n scripts/*.sh
```

## API 适配位置

vLLM 内部的 FastAPI/Pydantic 层负责接收 OpenAI 请求，Chat Template 把统一的
`messages` 转成 Qwen3 的 token 输入，`SamplingParams` 处理采样参数，推理引擎负责
调度和执行，`qwen3` reasoning parser 再把 `<think>` 内容转换为统一的
`reasoning` 字段。因此本项目无需重复实现 FastAPI 代理层。
