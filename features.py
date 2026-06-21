import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.sparse import csr_matrix

@dataclass(frozen=True)
class FraudIndicatorConfig:
    patterns: List[Tuple[str, re.Pattern]]

DEFAULT_FRAUD_INDICATORS = FraudIndicatorConfig(
    patterns=[
        ("mentions_whatsapp", re.compile(r"\bwhats?app\b", re.I)),
        ("mentions_telegram", re.compile(r"\btelegram\b", re.I)),
        ("mentions_signal", re.compile(r"\bsignal\b", re.I)),
        ("mentions_wechat", re.compile(r"\bwechat\b", re.I)),
        ("mentions_contact_immediately", re.compile(r"\b(contact|text|message)\s+(me|us)\s+(now|immediately|urgent)\b", re.I)),
        ("mentions_urgent", re.compile(r"\b(urgent|immediate(?:ly)?|asap)\b", re.I)),
        ("mentions_easy_money", re.compile(r"\b(easy|quick)\s+(money|cash|income)\b", re.I)),
        ("mentions_work_from_home", re.compile(r"\b(work\s*from\s*home|wfh|remote)\b", re.I)),
        ("mentions_no_experience", re.compile(r"\b(no\s+experience|no\s+exp|fresh\s+graduate|fresh\s+grad)\b", re.I)),
        ("mentions_high_pay", re.compile(r"\b(\$\s?\d{3,}|\brm\s?\d{3,}|usd\s?\d{3,})\b", re.I)),
        ("mentions_fee", re.compile(r"\b(fee|registration\s+fee|processing\s+fee|payment\s+required)\b", re.I)),
        ("mentions_bank", re.compile(r"\b(bank\s+account|banking|account\s+details)\b", re.I)),
        ("mentions_wire_transfer", re.compile(r"\b(wire\s+transfer|western\s+union|moneygram)\b", re.I)),
        ("mentions_crypto", re.compile(r"\b(crypto|bitcoin|btc|usdt|ethereum|wallet\s+address)\b", re.I)),
        ("mentions_gift_cards", re.compile(r"\b(gift\s*card|itunes|steam\s+card|google\s+play\s+card)\b", re.I)),
        ("mentions_personal_info", re.compile(r"\b(passport|ic\s+number|ssn|social\s+security|bank\s+statement)\b", re.I)),
        ("mentions_interview_skipped", re.compile(r"\b(no\s+interview|interview\s+not\s+required)\b", re.I)),
    ]
)

def extract_fraud_indicators(
    text: str,
    config: FraudIndicatorConfig = DEFAULT_FRAUD_INDICATORS,
) -> Tuple[csr_matrix, List[str], Dict[str, int]]:
    """
    Returns:
      - sparse feature row (1, n_features)
      - feature names in column order
      - raw indicator counts (same keys as names)
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    counts: Dict[str, int] = {}
    for name, pattern in config.patterns:
        counts[name] = len(pattern.findall(text))

    feature_names = [name for name, _ in config.patterns]
    row = np.array([counts[name] for name in feature_names], dtype=np.float32).reshape(1, -1)
    return csr_matrix(row), feature_names, counts

def rule_based_fraud_flag(counts: Dict[str, int]) -> Tuple[bool, List[str]]:
    """
    Conservative override for obvious scam signals.
    Returns (is_fraud, reasons).
    """
    reasons: List[str] = []

    def hit(key: str) -> bool:
        return int(counts.get(key, 0)) > 0

    # Payment / financial extraction signals
    if hit("mentions_gift_cards"):
        reasons.append("gift_cards")
    if hit("mentions_wire_transfer"):
        reasons.append("wire_transfer")
    if hit("mentions_crypto"):
        reasons.append("crypto")

    # Identity / banking data harvesting signals
    if hit("mentions_personal_info"):
        reasons.append("personal_info")
    if hit("mentions_bank"):
        reasons.append("bank_details")

    # Upfront fee + (bank/crypto/personal info) is a strong scam combo
    if hit("mentions_fee") and (hit("mentions_bank") or hit("mentions_crypto") or hit("mentions_personal_info")):
        reasons.append("upfront_fee_plus_sensitive_info")

    # Interview skipped + urgent contact on chat apps is suspicious
    if hit("mentions_interview_skipped") and (hit("mentions_whatsapp") or hit("mentions_telegram")):
        reasons.append("no_interview_chat_app")

    # Generic threshold: many different indicators at once
    indicator_hits = sum(1 for k, v in counts.items() if int(v) > 0)
    if indicator_hits >= 5:
        reasons.append(f"many_indicators({indicator_hits})")

    return (len(reasons) > 0), reasons