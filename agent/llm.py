from __future__ import annotations

import json
import urllib.error
import urllib.request

from agent.config import LLMConfig
from agent.retriever import SearchResult


class LLMError(RuntimeError):
    pass


class OpenAICompatibleClient:
    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    def complete(
        self,
        question: str,
        role: str,
        results: list[SearchResult],
        system_prompt: str = "",
    ) -> str:
        if not self.config.enabled:
            raise LLMError("LLM is not configured")

        prompt = system_prompt.strip() or (
            "你是高校研究生教育管理政策问答助手。必须只依据用户提供的"
            "检索片段回答；如果片段不足，明确说明未检索到正式依据。"
            "不要编造政策、日期、流程、名单或个人信息。涉及个人个案、"
            "未公开名单、成绩明细、处分记录等敏感内容时，引导用户线下"
            "联系研究生院相关科室。回答应简洁、结构化，并在关键结论后"
            "标注来源编号，如[1]。"
        )
        messages = [
            {
                "role": "system",
                "content": prompt,
            },
            {
                "role": "user",
                "content": self._build_user_prompt(question, role, results),
            },
        ]
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "stream": False,
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self.config.base_url}/chat/completions",
            data=data,
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise LLMError(f"LLM HTTP error {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc

        try:
            return body["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected LLM response: {body}") from exc

    def complete_direct(self, question: str, role: str, system_prompt: str = "") -> str:
        if not self.config.enabled:
            raise LLMError("LLM is not configured")

        prompt = system_prompt.strip() or (
            "你是研究生管理问答智能体的本地模型测试版。当前未启用学校知识库检索，"
            "因此不能给出确定的学校制度条款、日期、审批结论或个人资格判断。"
            "你可以解释一般办事思路、提醒用户需要查阅哪些正式文件，并明确说明"
            "最终以学校、学院和研究生院正式文件及审核结果为准。"
        )
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": f"用户角色：{role}\n用户问题：{question}\n请简洁回答。",
                },
            ],
            "temperature": self.config.temperature,
            "stream": False,
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self.config.base_url}/chat/completions",
            data=data,
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise LLMError(f"LLM HTTP error {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc

        try:
            return body["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected LLM response: {body}") from exc

    @staticmethod
    def _build_user_prompt(question: str, role: str, results: list[SearchResult]) -> str:
        context_lines: list[str] = []
        for index, result in enumerate(results, start=1):
            chunk = result.chunk
            context_lines.append(
                "\n".join(
                    [
                        f"[{index}] 文件：{chunk.source_path}",
                        f"标题：{chunk.title}",
                        f"行号：{chunk.start_line}-{chunk.end_line}",
                        f"内容：{chunk.text}",
                    ]
                )
            )

        return "\n\n".join(
            [
                f"用户角色：{role}",
                f"用户问题：{question}",
                "检索片段：",
                "\n\n---\n\n".join(context_lines),
                "请给出答复。若依据不足，请先说明不足，再给出需要补充的资料类型。",
            ]
        )
