from __future__ import annotations

import unittest

from agent.loader import DocumentChunk
from agent.retriever import BM25Retriever


class RetrieverTest(unittest.TestCase):
    def test_chinese_policy_query_returns_relevant_chunk(self) -> None:
        chunks = [
            DocumentChunk(
                id="a",
                source_path="policy.md",
                title="开题流程",
                text="研究生开题应提交开题报告，并经导师和学院审核。",
                start_line=1,
                end_line=2,
            ),
            DocumentChunk(
                id="b",
                source_path="degree.md",
                title="学位授予",
                text="学位论文答辩通过后，按学位授予细则提交材料。",
                start_line=1,
                end_line=2,
            ),
        ]
        results = BM25Retriever(chunks).search("开题需要提交什么材料", top_k=1, min_score=0)
        self.assertEqual(results[0].chunk.id, "a")


if __name__ == "__main__":
    unittest.main()

