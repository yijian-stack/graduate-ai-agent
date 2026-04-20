from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from agent.config import AgentConfig, load_config
from agent.guardrails import check_input, check_output
from agent.llm import LLMError, OpenAICompatibleClient
from agent.loader import DocumentChunk, load_chunks
from agent.local_model import LocalHFClient, LocalModelError
from agent.retriever import BM25Retriever, SearchResult


@dataclass(frozen=True)
class Answer:
    answer: str
    blocked: bool
    reasons: tuple[str, ...]
    sources: tuple[dict[str, object], ...]
    model_used: str
    knowledge_count: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class GraduateAssistant:
    def __init__(self, config: AgentConfig | None = None) -> None:
        self.config = config or load_config()
        self.llm = OpenAICompatibleClient(self.config.llm)
        self.local_model = LocalHFClient(self.config.local_model)
        self.rebuild()

    def rebuild(self) -> None:
        self.chunks: list[DocumentChunk] = load_chunks()
        self.retriever = BM25Retriever(self.chunks)

    def answer(self, question: str, role: str = "student") -> Answer:
        normalized_question = question.strip()
        if not normalized_question:
            return Answer(
                answer="请先输入一个具体问题，例如：开题流程需要哪些材料？",
                blocked=False,
                reasons=tuple(),
                sources=tuple(),
                model_used="none",
                knowledge_count=len(self.chunks),
            )

        guardrail = check_input(normalized_question, self.config.guardrails)
        if guardrail.blocked:
            return Answer(
                answer=(
                    "这个问题可能包含个人隐私或需线下核验的信息。为了保护学生信息，"
                    f"请删除身份证号、手机号、成绩明细等内容后再问；如属具体个案，请联系{self.config.office_contact}办理。"
                ),
                blocked=True,
                reasons=guardrail.reasons,
                sources=tuple(),
                model_used="guardrail",
                knowledge_count=len(self.chunks),
            )

        answer_mode = self.config.answer_mode
        if answer_mode not in {"auto", "retrieval", "rag", "llm_only", "local_rag", "local_only"}:
            answer_mode = "auto"

        if answer_mode == "llm_only":
            return self._answer_llm_only(normalized_question, role)
        if answer_mode == "local_only":
            return self._answer_local_only(normalized_question, role)

        results = self.retriever.search(
            normalized_question,
            top_k=self.config.retrieval.top_k,
            min_score=self.config.retrieval.min_score,
        )
        if not results:
            return Answer(
                answer=self._not_found_answer(),
                blocked=False,
                reasons=tuple(),
                sources=tuple(),
                model_used="retrieval",
                knowledge_count=len(self.chunks),
            )

        model_used = "extractive"
        if self.local_model.enabled and answer_mode in {"auto", "local_rag"}:
            try:
                answer_text = self.local_model.complete_rag(normalized_question, role, results)
                model_used = self.local_model.model_name
            except LocalModelError as exc:
                answer_text = self._extractive_answer(normalized_question, results)
                answer_text += f"\n\n备注：本地模型调用失败，已切换为检索式回答。错误：{exc}"
        elif self.config.llm.enabled and answer_mode in {"auto", "rag"}:
            try:
                answer_text = self.llm.complete(
                    normalized_question,
                    role,
                    results,
                    system_prompt=self.config.system_prompt,
                )
                model_used = self.config.llm.model
            except LLMError as exc:
                answer_text = self._extractive_answer(normalized_question, results)
                answer_text += f"\n\n备注：大模型接口调用失败，已切换为检索式回答。错误：{exc}"
        else:
            answer_text = self._extractive_answer(normalized_question, results)

        output_guardrail = check_output(answer_text, self.config.guardrails)
        if output_guardrail.blocked:
            return Answer(
                answer=(
                    "检索结果可能涉及未公开或个人敏感信息，系统已停止输出。"
                    f"请联系{self.config.office_contact}进行线下核验。"
                ),
                blocked=True,
                reasons=output_guardrail.reasons,
                sources=tuple(self._source_dicts(results)),
                model_used="output_guardrail",
                knowledge_count=len(self.chunks),
            )

        answer_text = self._append_sources(answer_text, results)
        return Answer(
            answer=answer_text,
            blocked=False,
            reasons=tuple(),
            sources=tuple(self._source_dicts(results)),
            model_used=model_used,
            knowledge_count=len(self.chunks),
        )

    def _answer_llm_only(self, question: str, role: str) -> Answer:
        if not self.config.llm.enabled:
            return Answer(
                answer=(
                    "当前已切换到“仅本地模型”测试模式，但还没有配置模型接口。\n\n"
                    "如果用 Ollama，可以先安装 Ollama 并运行：\n"
                    "1. ollama pull qwen2.5:1.5b\n"
                    "2. ollama serve\n"
                    "3. 复制 .env.ollama.example 为 .env 后重启本服务。"
                ),
                blocked=False,
                reasons=tuple(),
                sources=tuple(),
                model_used="llm_only_unconfigured",
                knowledge_count=len(self.chunks),
            )
        try:
            answer_text = self.llm.complete_direct(
                question,
                role,
                system_prompt=self.config.direct_system_prompt,
            )
        except LLMError as exc:
            return Answer(
                answer=f"本地模型接口调用失败：{exc}",
                blocked=False,
                reasons=tuple(),
                sources=tuple(),
                model_used="llm_only_error",
                knowledge_count=len(self.chunks),
            )

        output_guardrail = check_output(answer_text, self.config.guardrails)
        if output_guardrail.blocked:
            return Answer(
                answer=(
                    "模型输出可能涉及未公开或个人敏感信息，系统已停止输出。"
                    f"请联系{self.config.office_contact}进行线下核验。"
                ),
                blocked=True,
                reasons=output_guardrail.reasons,
                sources=tuple(),
                model_used="output_guardrail",
                knowledge_count=len(self.chunks),
            )

        return Answer(
            answer=answer_text,
            blocked=False,
            reasons=tuple(),
            sources=tuple(),
            model_used=self.config.llm.model,
            knowledge_count=len(self.chunks),
        )

    def _answer_local_only(self, question: str, role: str) -> Answer:
        if not self.local_model.enabled:
            return Answer(
                answer=(
                    "当前已切换到“仅本地小模型”模式，但还没有配置 LOCAL_MODEL_NAME。"
                    "请在 .env 中设置 LOCAL_MODEL_NAME=Qwen/Qwen2.5-0.5B-Instruct 后重启服务。"
                ),
                blocked=False,
                reasons=tuple(),
                sources=tuple(),
                model_used="local_only_unconfigured",
                knowledge_count=len(self.chunks),
            )
        try:
            answer_text = self.local_model.complete_direct(question, role)
        except LocalModelError as exc:
            return Answer(
                answer=f"本地模型调用失败：{exc}",
                blocked=False,
                reasons=tuple(),
                sources=tuple(),
                model_used="local_only_error",
                knowledge_count=len(self.chunks),
            )
        output_guardrail = check_output(answer_text, self.config.guardrails)
        if output_guardrail.blocked:
            return Answer(
                answer=(
                    "模型输出可能涉及未公开或个人敏感信息，系统已停止输出。"
                    f"请联系{self.config.office_contact}进行线下核验。"
                ),
                blocked=True,
                reasons=output_guardrail.reasons,
                sources=tuple(),
                model_used="output_guardrail",
                knowledge_count=len(self.chunks),
            )
        return Answer(
            answer=answer_text,
            blocked=False,
            reasons=tuple(),
            sources=tuple(),
            model_used=self.local_model.model_name,
            knowledge_count=len(self.chunks),
        )

    def _not_found_answer(self) -> str:
        return "\n".join(
            [
                "当前知识库未检索到可以支撑回答的正式依据。",
                "",
                "建议优先补充这些资料：研究生管理办法、学位授予细则、培养方案、课程目录与开课规则、开题/中期/答辩流程、学院差异化规则、脱敏后的历史问答。",
                "",
                f"在补充前，涉及具体政策口径的问题建议以{self.config.office_contact}发布的正式文件或线下答复为准。",
            ]
        )

    def _extractive_answer(self, question: str, results: list[SearchResult]) -> str:
        top = results[0].chunk
        selected = self._select_relevant_sentences(question, results)
        has_policy_source = any(
            result.chunk.source_path.startswith("data\\knowledge")
            and "首版知识库说明" not in result.chunk.source_path
            for result in results
        )
        source_label = f"《{top.source_path}》"
        lines = [
            f"根据当前知识库，与你的问题最相关的依据来自{source_label}。",
            "",
            "答复要点：",
        ]
        for index, sentence in enumerate(selected[:5], start=1):
            lines.append(f"{index}. {sentence}")
        if has_policy_source:
            lines.extend(
                [
                    "",
                    "办理提醒：涉及个人具体情况时，还需要以学院通知、研究生院审核结果和线下办理要求为准。",
                ]
            )
        else:
            lines.extend(
                [
                    "",
                    "提醒：当前命中的资料还不是完整正式制度库，建议继续补充学校正式文件后再用于对外服务。",
                ]
            )
        return "\n".join(lines)

    @staticmethod
    def _select_relevant_sentences(question: str, results: list[SearchResult]) -> list[str]:
        query_terms = [
            term
            for term in (
                "请假",
                "休学",
                "复学",
                "重修",
                "补考",
                "缓考",
                "免修",
                "开题",
                "中期",
                "答辩",
                "学位",
                "博士",
                "硕士",
                "课程",
                "考核",
                "注册",
                "退学",
                "转专业",
                "创新成果",
                "批准",
                "申请",
            )
            if term in question
        ]
        scored: list[tuple[int, int, str]] = []
        seen: set[str] = set()
        for result_index, result in enumerate(results):
            text = re.sub(r"\s+", " ", result.chunk.text.strip())
            sentences = re.split(r"(?<=[。；;])", text)
            for sentence in sentences:
                sentence = sentence.strip()
                if len(sentence) < 12 or sentence in seen or sentence.startswith(("加的", "。", "；")):
                    continue
                if "请假" in question and "教师" not in question and ("教师" in sentence or "调课" in sentence):
                    continue
                if "请假" in question and not any(word in sentence for word in ("请假", "2周", "两周", "因事", "因病")):
                    continue
                score = sum(5 for term in query_terms if term in sentence)
                score += sum(1 for word in ("应当", "必须", "可以", "不得", "批准", "申请", "办理") if word in sentence)
                if "请假" in question:
                    if "由所在学院" in sentence or "报研究生院批准" in sentence:
                        score += 15
                    if "2周以内" in sentence or "2周以上" in sentence or "超过2周" in sentence:
                        score += 8
                    if "自动退学" in sentence:
                        score -= 6
                if "休学" in question and "休学期满" in sentence:
                    score += 10
                if ("重修" in question or "补考" in question) and "课程考核不合格" in sentence:
                    score += 10
                if score <= 0:
                    continue
                seen.add(sentence)
                scored.append((score, -result_index, sentence))
        scored.sort(reverse=True)
        selected = [sentence for _, _, sentence in scored[:5]]
        if selected:
            return selected

        fallback: list[str] = []
        for result in results[:3]:
            text = re.sub(r"\s+", " ", result.chunk.text.strip())
            if len(text) > 180:
                text = text[:180].rstrip() + "..."
            fallback.append(text)
        return fallback

    @staticmethod
    def _source_dicts(results: list[SearchResult]) -> list[dict[str, object]]:
        return [
            {
                "index": index,
                "file": result.chunk.source_path,
                "title": result.chunk.title,
                "start_line": result.chunk.start_line,
                "end_line": result.chunk.end_line,
                "score": result.score,
                "quote": result.chunk.text[:500],
            }
            for index, result in enumerate(results, start=1)
        ]

    def _append_sources(self, answer_text: str, results: list[SearchResult]) -> str:
        lines = [answer_text.rstrip(), "", "依据文件："]
        for index, result in enumerate(results, start=1):
            chunk = result.chunk
            lines.append(
                f"[{index}] {chunk.source_path}，{chunk.title}，第 {chunk.start_line}-{chunk.end_line} 行"
            )
        lines.append("")
        lines.append("原始条文：")
        for index, result in enumerate(results[:3], start=1):
            quote = result.chunk.text.strip().replace("\n", " ")
            if len(quote) > 260:
                quote = quote[:260].rstrip() + "..."
            lines.append(f"[{index}] {quote}")
        return "\n".join(lines)
