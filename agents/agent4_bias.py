"""
Agent 4: Bias Detection & Human-in-the-Loop Escalation
=======================================================
Detects potential demographic bias signals in:
  - Resume text (name, location, institution proxies)
  - Scoring distributions across the pool
  - Keyword stuffing patterns

Flags edge cases for human review to ensure fair hiring.
"""

import re
import json
import logging
import asyncio
from dataclasses import dataclass, field, asdict
from typing import Optional

from anthropic import AsyncAnthropic
from agents.agent1_parser import CandidateProfile
from agents.agent2_scorer import ScoringResult

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Data Models
# ──────────────────────────────────────────────

@dataclass
class BiasFlag:
    flag_type: str           # "demographic_signal" | "keyword_stuffing" | "score_anomaly" | "data_anomaly"
    severity: str            # "low" | "medium" | "high"
    description: str
    recommendation: str


@dataclass
class BiasReport:
    candidate_id: str
    full_name: str
    flags: list[BiasFlag] = field(default_factory=list)
    requires_human_review: bool = False
    adjusted_score: Optional[float] = None
    original_score: Optional[float] = None
    audit_note: str = ""

    def to_dict(self):
        d = asdict(self)
        d["flags"] = [asdict(f) for f in self.flags]
        return d


# ──────────────────────────────────────────────
# Bias Detection Agent
# ──────────────────────────────────────────────

class BiasDetectorAgent:
    """
    Agent 4: Detects bias signals and data anomalies.
    Escalates edge cases to human reviewers.
    """

    # Signals that may carry demographic information (to be treated carefully)
    DEMOGRAPHIC_PROXIES = [
        r"\b(he|she|his|her|him)\b",              # gendered pronouns
        r"\b(married|single|divorced|mother|father|children)\b",  # family status
        r"\b(born in|nationality|citizen of|religion)\b",
        r"\b\d{4}\s*(batch|pass(?:ed)?|graduate)\b",  # graduation year (age proxy)
    ]

    # Keywords that suggest padding/stuffing
    STUFFING_INDICATORS = [
        r"(python.{0,20}){4,}",   # repeated skill mentions
        r"(machine learning.{0,30}){3,}",
        r"(aws.{0,20}){4,}",
    ]

    LLM_SYSTEM = """You are a hiring fairness auditor. Analyse this candidate profile and scoring result.
Identify any potential bias signals or anomalies. Return ONLY JSON:
{
  "demographic_signals_found": boolean,
  "demographic_description": "string or null",
  "keyword_stuffing_detected": boolean,
  "stuffing_description": "string or null",
  "data_anomalies": ["list of anomalies"],
  "score_seems_fair": boolean,
  "score_concern": "string or null",
  "requires_human_review": boolean,
  "audit_note": "string"
}"""

    def __init__(self, api_key: Optional[str] = None):
        self.client = AsyncAnthropic(api_key=api_key)
        self.model = "claude-sonnet-4-6"

    # ── Rule-Based Checks ────────────────────

    def _check_demographic_proxies(self, text: str) -> list[BiasFlag]:
        """Scan resume text for demographic signals that shouldn't affect scoring."""
        flags = []
        text_lower = text.lower()
        for pattern in self.DEMOGRAPHIC_PROXIES:
            if re.search(pattern, text_lower):
                flags.append(BiasFlag(
                    flag_type="demographic_signal",
                    severity="medium",
                    description=f"Demographic proxy detected (pattern: {pattern[:30]}...)",
                    recommendation="Remove or anonymise demographic information before scoring."
                ))
                break  # one flag is enough
        return flags

    def _check_keyword_stuffing(self, text: str) -> list[BiasFlag]:
        """Detect suspiciously repeated keywords."""
        flags = []
        for pattern in self.STUFFING_INDICATORS:
            if re.search(pattern, text.lower()):
                flags.append(BiasFlag(
                    flag_type="keyword_stuffing",
                    severity="high",
                    description="Suspicious keyword repetition detected — possible ATS gaming.",
                    recommendation="Apply 20% penalty to skill score; flag for manual review."
                ))
                break
        return flags

    def _check_timeline_anomalies(self, profile: CandidateProfile) -> list[BiasFlag]:
        """Detect impossible date overlaps or suspiciously short tenures."""
        flags = []
        dates = []
        for exp in profile.experience:
            try:
                start_year = int(str(exp.start_date)[:4])
                end_year = int(str(exp.end_date)[:4]) if exp.end_date != "Present" else 2025
                dates.append((start_year, end_year, exp.company))
            except ValueError:
                continue

        # Check for overlaps
        for i in range(len(dates)):
            for j in range(i + 1, len(dates)):
                s1, e1, c1 = dates[i]
                s2, e2, c2 = dates[j]
                if s2 < e1 and s1 < e2:  # overlap
                    flags.append(BiasFlag(
                        flag_type="data_anomaly",
                        severity="medium",
                        description=f"Timeline overlap: {c1} and {c2} appear to overlap.",
                        recommendation="Verify employment dates with candidate during interview."
                    ))

        return flags

    def _check_score_anomaly(self, result: ScoringResult, pool_scores: list[float]) -> list[BiasFlag]:
        """Flag if a candidate's score is a statistical outlier."""
        flags = []
        if len(pool_scores) < 3:
            return flags
        import numpy as np
        mean = np.mean(pool_scores)
        std = np.std(pool_scores)
        z = (result.final_score - mean) / (std + 1e-9)
        if abs(z) > 2.5:
            flags.append(BiasFlag(
                flag_type="score_anomaly",
                severity="low",
                description=f"Score is a statistical outlier (z={z:.2f}). Could indicate edge case.",
                recommendation="Human reviewer should spot-check this candidate's score card."
            ))
        return flags

    # ── LLM Deep Analysis ───────────────────

    async def _llm_audit(self, profile: CandidateProfile, result: ScoringResult) -> dict:
        user_msg = f"""CANDIDATE:
Name: {profile.full_name}
Skills: {', '.join(profile.skills[:10])}
Raw text excerpt: {profile.raw_text[:800]}

SCORING RESULT:
Final Score: {result.final_score}
Rank: {result.rank}
Top Reasons: {result.top_reasons}
Concerns: {result.concerns}"""

        response = await self.client.messages.create(
            model=self.model,
            max_tokens=512,
            system=self.LLM_SYSTEM,
            messages=[{"role": "user", "content": user_msg}]
        )
        raw = response.content[0].text.strip()
        raw = re.sub(r"^```json\s*|```$", "", raw, flags=re.MULTILINE).strip()
        return json.loads(raw)

    # ── Main Entry Point ────────────────────

    async def analyse(
        self,
        profile: CandidateProfile,
        result: ScoringResult,
        pool_scores: list[float]
    ) -> BiasReport:
        """Run all bias checks on a candidate."""
        flags: list[BiasFlag] = []

        # Rule-based checks (fast, no API cost)
        flags += self._check_demographic_proxies(profile.raw_text)
        flags += self._check_keyword_stuffing(profile.raw_text)
        flags += self._check_timeline_anomalies(profile)
        flags += self._check_score_anomaly(result, pool_scores)

        # LLM deep audit
        try:
            llm = await self._llm_audit(profile, result)
            if llm.get("demographic_signals_found") and llm.get("demographic_description"):
                flags.append(BiasFlag(
                    flag_type="demographic_signal",
                    severity="medium",
                    description=llm["demographic_description"],
                    recommendation="Review and anonymise before presenting to hiring panel."
                ))
            if llm.get("keyword_stuffing_detected") and llm.get("stuffing_description"):
                flags.append(BiasFlag(
                    flag_type="keyword_stuffing",
                    severity="high",
                    description=llm["stuffing_description"],
                    recommendation="Reduce skill score by 15–20% and flag for review."
                ))
            audit_note = llm.get("audit_note", "")
            requires_human = llm.get("requires_human_review", False)
        except Exception as e:
            logger.error(f"LLM audit failed for {profile.candidate_id}: {e}")
            audit_note = "LLM audit unavailable."
            requires_human = bool(flags)

        high_flags = [f for f in flags if f.severity == "high"]
        requires_human = requires_human or bool(high_flags)

        report = BiasReport(
            candidate_id=profile.candidate_id,
            full_name=profile.full_name,
            flags=flags,
            requires_human_review=requires_human,
            original_score=result.final_score,
            adjusted_score=result.final_score,  # adjustments can be applied here
            audit_note=audit_note
        )

        logger.info(
            f"Bias check [{profile.candidate_id}]: "
            f"{len(flags)} flags, human_review={requires_human}"
        )
        return report

    async def analyse_pool(
        self,
        pairs: list[tuple[CandidateProfile, ScoringResult]]
    ) -> list[BiasReport]:
        """Analyse all candidates; compute pool stats first."""
        pool_scores = [r.final_score for _, r in pairs]
        tasks = [self.analyse(p, r, pool_scores) for p, r in pairs]
        return await asyncio.gather(*tasks)