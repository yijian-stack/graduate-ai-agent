from __future__ import annotations

import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent.service import GraduateAssistant  # noqa: E402


def main() -> None:
    assistant = GraduateAssistant()
    print("研究生管理智能问答 CLI")
    print(f"已加载知识片段：{len(assistant.chunks)}")
    print("输入 exit 退出。")
    while True:
        question = input("\n问题> ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            break
        answer = assistant.answer(question)
        print("\n" + answer.answer)


if __name__ == "__main__":
    main()

