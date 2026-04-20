# 本地小模型测试说明

本项目支持把检索临时关掉，直接接本地小模型做体验测试。这个模式适合 8GB 显存电脑验证“大模型大脑接入后回答是否更自然”，不适合正式政策问答上线。

## 推荐模型

8GB 显存建议先用：

```text
qwen2.5:1.5b
```

如果电脑比较稳，再尝试：

```text
qwen2.5:3b
```

不建议一开始用 7B/8B，容易卡顿或显存不足。

## 使用 Ollama

安装 Ollama 后运行：

```powershell
ollama pull qwen2.5:1.5b
ollama serve
```

复制配置：

```powershell
Copy-Item .env.ollama.example .env
```

启动 Web 服务：

```powershell
python app\main.py --host 127.0.0.1 --port 8000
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

## 重要提醒

`llm_only` 不读取学校知识库，所以不能作为正式政策口径。正式上线应使用 `rag`，让模型只依据学校文件回答并保留引用来源。

