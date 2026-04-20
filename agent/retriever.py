from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from agent.loader import DocumentChunk


WORD_RE = re.compile(r"[A-Za-z0-9_]+")
CHINESE_RE = re.compile(r"[\u4e00-\u9fff]+")

DOMAIN_TERMS = (
    "请假",
    "休学",
    "复学",
    "重修",
    "补考",
    "缓考",
    "免修",
    "先修",
    "学位",
    "博士",
    "硕士",
    "开题",
    "中期",
    "答辩",
    "注册",
    "退学",
    "转专业",
    "课程",
    "考核",
    "成绩",
    "创新成果",
    "培养方案",
    "审批",
    "批准",
)

TERM_EXPANSIONS = {
    "请假": ("请假手续", "因事", "因病", "批准", "学院批准", "研究生院批准", "2周"),
    "休学": ("休学期满", "复学申请", "继续休学", "健康证明", "复学资格"),
    "重修": ("补考", "课程考核不合格", "教务系统", "选课重修", "改修"),
    "补考": ("重修", "课程考核不合格", "下一次开课", "成绩"),
    "学位": ("申请学位", "学位授予", "创新成果", "论文", "答辩"),
    "开题": ("开题报告", "开题考核", "未通过", "培养过程"),
}


def tokenize(text: str) -> list[str]:
    lowered = text.lower()
    tokens = WORD_RE.findall(lowered)
    for run in CHINESE_RE.findall(text):
        if len(run) == 1:
            tokens.append(run)
            continue
        tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
        if len(run) >= 3:
            tokens.extend(run[i : i + 3] for i in range(len(run) - 2))
    return tokens


@dataclass(frozen=True)
class SearchResult:
    chunk: DocumentChunk
    score: float


class BM25Retriever:
    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        self.doc_tokens = [tokenize(chunk.text + "\n" + chunk.title) for chunk in chunks]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avg_doc_length = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0
        self.term_frequencies = [Counter(tokens) for tokens in self.doc_tokens]
        doc_frequency: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            doc_frequency.update(set(tokens))
        self.idf = {
            term: math.log(1 + (len(chunks) - freq + 0.5) / (freq + 0.5))
            for term, freq in doc_frequency.items()
        }

    def search(self, query: str, top_k: int = 5, min_score: float = 0.15) -> list[SearchResult]:
        if not self.chunks:
            return []
        query_terms = tokenize(query)
        if not query_terms:
            return []

        k1 = 1.5
        b = 0.75
        scores: list[SearchResult] = []
        for chunk, frequencies, length in zip(self.chunks, self.term_frequencies, self.doc_lengths):
            score = 0.0
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                denominator = frequency + k1 * (1 - b + b * length / (self.avg_doc_length or 1))
                score += self.idf.get(term, 0.0) * frequency * (k1 + 1) / denominator
            score += self._domain_boost(query, chunk.text + "\n" + chunk.title)
            if score >= min_score:
                scores.append(SearchResult(chunk=chunk, score=round(score, 4)))
        return sorted(scores, key=lambda item: item.score, reverse=True)[:top_k]

    @staticmethod
    def _domain_boost(query: str, text: str) -> float:
        boost = 0.0
        for term in DOMAIN_TERMS:
            if term in query and term in text:
                boost += 8.0
                for expanded in TERM_EXPANSIONS.get(term, ()):
                    if expanded in text:
                        boost += 3.0
        return boost
