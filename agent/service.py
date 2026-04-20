from __future__ import annotations

from dataclasses import asdict, dataclass

from agent.config import AgentConfig, load_config
from agent.guardrails import check_input, check_output
from agent.llm import LLMError, OpenAICompatibleClient
from agent.loader import DocumentChunk, load_chunks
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
        if self.config.llm.enabled:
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
        has_policy_source = any(
            result.chunk.source_path.startswith("data\\knowledge")
            and "首版知识库说明" not in result.chunk.source_path
            for result in results
        )
        caveat = (
            "2. 以下为系统从正式资料中检索到的原文摘录。若涉及具体办理，请以原文件、学院通知和研究生院审核结果为准。"
            if has_policy_source
            else "2. 若这是正式制度问答，请继续补充学校正式文件；当前回答只能作为建设智能体的需求/方案参考。"
        )
        lines = [
            "已从现有知识库中检索到相关内容。当前未配置大模型接口，因此先给出可溯源的检索式答复：",
            "",
            f"问题：{question}",
            "",
            "可参考结论：",
            f"1. 最相关资料来自《{top.source_path}》的“{top.title}”部分。",
            caveat,
            "",
            "相关原文摘录：",
        ]
        for index, result in enumerate(results[:3], start=1):
            excerpt = result.chunk.text.strip().replace("\r\n", "\n")
            if len(excerpt) > 420:
                excerpt = excerpt[:420].rstrip() + "..."
            lines.append(f"[{index}] {excerpt}")
        return "\n".join(lines)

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
