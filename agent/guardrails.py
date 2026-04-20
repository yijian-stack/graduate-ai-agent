from __future__ import annotations

import re
from dataclasses import dataclass

from agent.config import GuardrailConfig


PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
ID_CARD_RE = re.compile(
    r"(?<!\d)\d{6}(?:18|19|20)\d{2}(?:0[1-9]|1[0-2])"
    r"(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"
)
BANK_CARD_RE = re.compile(r"(?<!\d)\d{16,19}(?!\d)")

DEFAULT_OFFLINE_TOPICS = (
    "未公开名单",
    "评审名单",
    "专家名单",
    "举报人",
    "个人成绩",
    "成绩单明细",
    "处分记录",
    "身份证",
    "银行卡",
)


@dataclass(frozen=True)
class GuardrailResult:
    blocked: bool
    reasons: tuple[str, ...]
    sanitized_text: str


def redact(text: str) -> str:
    text = PHONE_RE.sub("[手机号已隐藏]", text)
    text = ID_CARD_RE.sub("[身份证号已隐藏]", text)
    text = BANK_CARD_RE.sub("[银行卡号已隐藏]", text)
    return text


def check_input(text: str, config: GuardrailConfig) -> GuardrailResult:
    reasons: list[str] = []
    if PHONE_RE.search(text):
        reasons.append("输入包含疑似手机号")
    if ID_CARD_RE.search(text):
        reasons.append("输入包含疑似身份证号")
    if BANK_CARD_RE.search(text):
        reasons.append("输入包含疑似银行卡号")

    blocked_terms = set(DEFAULT_OFFLINE_TOPICS)
    blocked_terms.update(config.blocked_keywords)
    blocked_terms.update(config.offline_topics)
    for term in sorted(blocked_terms, key=len, reverse=True):
        if term and term in text:
            reasons.append(f"输入涉及需线下核验的敏感事项：{term}")
            break

    return GuardrailResult(
        blocked=bool(reasons),
        reasons=tuple(reasons),
        sanitized_text=redact(text),
    )


def check_output(text: str, config: GuardrailConfig) -> GuardrailResult:
    reasons: list[str] = []
    if PHONE_RE.search(text):
        reasons.append("输出包含疑似手机号")
    if ID_CARD_RE.search(text):
        reasons.append("输出包含疑似身份证号")
    if BANK_CARD_RE.search(text):
        reasons.append("输出包含疑似银行卡号")
    return GuardrailResult(bool(reasons), tuple(reasons), redact(text))
