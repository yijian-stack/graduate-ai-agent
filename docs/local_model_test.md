# 本地小模型测试说明

本项目支持直接接本地 Hugging Face 小模型做体验测试。这个模式适合 8GB 显存电脑验证“大模型大脑接入后回答是否更自然”，不适合正式高并发上线。

## 推荐模型

8GB 显存建议先用极小模型：

```text
Qwen/Qwen2.5-0.5B-Instruct
```

如果电脑比较稳，再尝试：

```text
Qwen/Qwen2.5-1.5B-Instruct
```

不建议一开始用 7B/8B，容易卡顿或显存不足。

## 当前默认测试方式

复制配置：

```powershell
Copy-Item .env.local.example .env
```

启动 Web 服务：

```powershell
python app\main.py --host 127.0.0.1 --port 8000
```

首次提问时会自动下载 `Qwen/Qwen2.5-0.5B-Instruct`。如果 Hugging Face 访问慢，`.env.local.example` 已经配置 `HF_ENDPOINT=https://hf-mirror.com`。

## 可选：使用 Ollama

如果你更喜欢 Ollama，也可以复制 `.env.ollama.example` 为 `.env`：

```powershell
ollama pull qwen2.5:1.5b
Copy-Item .env.ollama.example .env
```

打开：

```text
http://127.0.0.1:8000
```

## 模式说明

`ANSWER_MODE` 支持：

| 模式 | 说明 |
| --- | --- |
| auto | 有模型就用 RAG，没模型就用本地检索式回答 |
| retrieval | 强制只用检索式回答 |
| rag | 知识库检索 + 大模型整理回答 |
| llm_only | 关闭检索，只问模型，适合本地小模型测试 |
| local_rag | 知识库检索 + 本地 Hugging Face 小模型 |
| local_only | 关闭检索，只问本地 Hugging Face 小模型 |

## 重要提醒

`local_only` 和 `llm_only` 不读取学校知识库，所以不能作为正式政策口径。正式上线应使用 `rag` 或 `local_rag`，让模型只依据学校文件回答并保留引用来源。
