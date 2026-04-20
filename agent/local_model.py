from __future__ import annotations

from dataclasses import dataclass
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.retriever import SearchResult


class LocalModelError(RuntimeError):
    pass


@dataclass(frozen=True)
class LocalModelConfig:
    model_name: str = ""
    max_new_tokens: int = 420
    temperature: float = 0.2

    @property
    def enabled(self) -> bool:
        return bool(self.model_name)


class LocalHFClient:
    def __init__(self, config: LocalModelConfig) -> None:
        self.config = config
        self._tokenizer = None
        self._model = None
        self._device = "cpu"

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    @property
    def model_name(self) -> str:
        return self.config.model_name

    def complete_rag(self, question: str, role: str, results: list["SearchResult"]) -> str:
        prompt = self._build_rag_prompt(question, role, results)
        return self._generate(prompt)

    def complete_direct(self, question: str, role: str) -> str:
        prompt = "\n".join(
            [
                "你是研究生管理问答智能体的本地小模型测试版。",
                "当前未使用学校知识库检索，因此不能给出确定的制度条款、日期、审批结论或个人资格判断。",
                "请说明一般处理思路，并提醒用户以学校、学院和研究生院正式文件及审核结果为准。",
                f"用户角色：{role}",
                f"用户问题：{question}",
            ]
        )
        return self._generate(prompt)

    def _load(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        if not self.config.enabled:
            raise LocalModelError("LOCAL_MODEL_NAME is not configured")

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise LocalModelError("需要安装 torch 和 transformers 才能使用本地模型") from exc

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self._device == "cuda" else torch.float32
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                torch_dtype=dtype,
            ).to(self._device)
            self._model.eval()
        except Exception as exc:  # noqa: BLE001
            raise LocalModelError(f"本地模型加载失败：{exc}") from exc

    def _generate(self, prompt: str) -> str:
        self._load()
        assert self._model is not None
        assert self._tokenizer is not None

        try:
            import torch
        except ImportError as exc:
            raise LocalModelError("需要安装 torch 才能使用本地模型") from exc

        messages = [
            {
                "role": "system",
                "content": (
                    "你是高校研究生教育管理政策问答助手。回答必须简洁、结构化。"
                    "如提供了资料片段，只能依据资料片段作答；资料不足时要说明不足。"
                    "不要编造政策、日期、审批结果、名单或个人信息。"
                ),
            },
            {"role": "user", "content": prompt},
        ]
        if hasattr(self._tokenizer, "apply_chat_template"):
            text = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            text = "\n\n".join(message["content"] for message in messages)

        inputs = self._tokenizer(text, return_tensors="pt", truncation=True, max_length=3072)
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        with torch.inference_mode():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=self.config.temperature > 0,
                temperature=max(self.config.temperature, 0.01),
                top_p=0.9,
                repetition_penalty=1.08,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        generated = output_ids[0][inputs["input_ids"].shape[-1] :]
        return self._tokenizer.decode(generated, skip_special_tokens=True).strip()

    @staticmethod
    def _build_rag_prompt(question: str, role: str, results: list["SearchResult"]) -> str:
        context_lines: list[str] = []
        for index, result in enumerate(results[:3], start=1):
            chunk = result.chunk
            text = LocalHFClient._select_context(question, chunk.text)
            context_lines.append(f"[{index}] {text}")
        return "\n\n".join(
            [
                f"用户角色：{role}",
                f"用户问题：{question}",
                "可用依据：",
                "\n\n---\n\n".join(context_lines),
                "请按这个格式回答：\n答复：用2-4条直接回答问题。\n依据：列出用到的编号，如[1][2]。\n不要输出无关条文，不要编造。",
            ]
        )

    @staticmethod
    def _select_context(question: str, text: str) -> str:
        text = re.sub(r"\s+", " ", text.strip())
        terms = [
            term
            for term in (
                "请假",
                "2周",
                "两周",
                "因事",
                "因病",
                "休学",
                "复学",
                "重修",
                "补考",
                "缓考",
                "学位",
                "博士",
                "硕士",
                "开题",
                "答辩",
                "批准",
                "申请",
                "课程",
                "考核",
            )
            if term in question
        ]
        scored: list[tuple[int, str]] = []
        for sentence in re.split(r"(?<=[。；;])", text):
            sentence = sentence.strip()
            if len(sentence) < 10:
                continue
            if "请假" in question and not any(word in sentence for word in ("请假", "2周", "两周", "因事", "因病")):
                continue
            score = sum(5 for term in terms if term in sentence)
            score += sum(1 for word in ("应当", "必须", "可以", "不得", "批准", "申请", "办理") if word in sentence)
            if "请假" in question and ("2周以内" in sentence or "2周以上" in sentence or "超过2周" in sentence):
                score += 10
            if score > 0:
                scored.append((score, sentence))
        scored.sort(reverse=True)
        selected = [sentence for _, sentence in scored[:2]]
        if selected:
            return " ".join(selected)
        return text[:360].rstrip() + ("..." if len(text) > 360 else "")
