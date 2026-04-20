# 研究生管理智能问答首版

这是一个可先跑起来的研究生管理问答智能体原型，面向学生管理、学位、课程、培养等政策咨询。它的核心原则是：先检索学校资料，再回答；资料不足就说明不足；每次回答都保留依据文件和原始条文。

当前目录已有 `discribe.md`，系统会自动把它和 `data/knowledge` 中的 Markdown/TXT/CSV 文件纳入知识库。

## 快速启动

```powershell
python app\main.py --host 127.0.0.1 --port 8000
```

浏览器打开：

```text
http://127.0.0.1:8000
```

## 添加学校资料

1. 把正式制度文件转成 Markdown、TXT 或 CSV。
2. 放入 `data/knowledge`。
3. 在页面点击“重建知识库索引”，或重启服务。

首批建议资料见 [docs/materials_checklist.md](docs/materials_checklist.md)。

## 接入大模型

不配置大模型时，系统会使用本地检索式回答，适合先验证知识库和出处。

要接入学校已有模型网关或私有云模型，复制 `.env.example` 为 `.env`，填写 OpenAI-compatible 接口：

```text
LLM_BASE_URL=https://你的模型网关/v1
LLM_API_KEY=你的密钥
LLM_MODEL=你的模型名
```

然后重启服务。系统会把检索到的资料片段发给模型，并要求模型只依据片段回答。

## 本地小模型测试

8GB 显存电脑可以先用 Ollama 跑小模型测试。复制 `.env.ollama.example` 为 `.env` 后，系统会切到 `ANSWER_MODE=llm_only`，也就是临时关闭检索、直接问本地模型：

```powershell
ollama pull qwen2.5:1.5b
Copy-Item .env.ollama.example .env
python app\main.py --host 127.0.0.1 --port 8000
```

详细说明见 [docs/local_model_test.md](docs/local_model_test.md)。正式政策问答建议使用 `ANSWER_MODE=rag`。

## 转换 PDF/Word/Excel

首版 Web 服务不强制安装依赖。需要批量转换文件时：

```powershell
pip install -r requirements-optional.txt
python scripts\convert_sources.py data\incoming data\knowledge
```

支持范围：

- PDF：需要 `pypdf`
- Word：需要 `python-docx`
- Excel：需要 `openpyxl`
- TXT/Markdown/CSV：无需额外依赖

## 命令行试问

```powershell
python scripts\chat_cli.py
```

## 目录说明

```text
agent/                 核心问答逻辑
app/main.py            本地 Web 服务
static/index.html      问答页面
config/agent_config.json  名称、联系方式、检索参数、敏感词配置
data/knowledge/        学校正式资料放这里
data/incoming/         原始待转换资料可先放这里
docs/                  行动方案、资料清单、部署方案、验收方案
scripts/               辅助脚本
tests/                 基础测试
```

## 部署建议

首版推荐先用“应用服务 + 本地知识库检索 + 学校/私有云模型接口”。这样应用服务器不需要 GPU，可以先用 4 vCPU / 8-16 GB 内存启动试点。完整部署建议见 [docs/deployment_plan.md](docs/deployment_plan.md)。

## 下一步

1. 补充正式政策资料，优先补 A 类资料。
2. 整理 50-100 条高频问答作为验收集。
3. 小范围试运行并记录错误回答。
4. 再根据真实并发和安全要求决定是否私有化部署大模型。
