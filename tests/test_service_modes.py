from __future__ import annotations

import unittest

from agent.config import AgentConfig
from agent.service import GraduateAssistant


class ServiceModeTest(unittest.TestCase):
    def test_llm_only_without_model_explains_configuration(self) -> None:
        assistant = GraduateAssistant(AgentConfig(answer_mode="llm_only"))
        answer = assistant.answer("开题需要什么材料？")
        self.assertEqual(answer.model_used, "llm_only_unconfigured")
        self.assertIn("Ollama", answer.answer)
        self.assertFalse(answer.sources)


if __name__ == "__main__":
    unittest.main()

