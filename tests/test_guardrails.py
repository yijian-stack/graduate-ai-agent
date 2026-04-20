from __future__ import annotations

import unittest

from agent.config import GuardrailConfig
from agent.guardrails import check_input, redact


class GuardrailTest(unittest.TestCase):
    def test_phone_number_is_blocked(self) -> None:
        result = check_input("我的手机号是13812345678，帮我查答辩资格", GuardrailConfig())
        self.assertTrue(result.blocked)
        self.assertIn("输入包含疑似手机号", result.reasons)

    def test_id_card_is_redacted(self) -> None:
        masked = redact("身份证号110101199901011234")
        self.assertIn("[身份证号已隐藏]", masked)

    def test_normal_policy_question_is_allowed(self) -> None:
        result = check_input("开题流程需要哪些材料？", GuardrailConfig())
        self.assertFalse(result.blocked)


if __name__ == "__main__":
    unittest.main()

