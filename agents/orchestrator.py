"""
Orchestrator
============
Coordinates all 4 agents in a single async pipeline run.
Exposes a clean run_pipeline() entry point used by the API.
"""

import logging
import asyncio
from dataclasses import dataclass, field
from typing import Optional

from agents.agent1_parser import ResumeParserAgent, CandidateProfile
from agents.agent2_scorer import SemanticScorerAgent, ScoringResult
from agents.agent3_outreach import OutreachAgent
from agents.agent4_bias import BiasDetectorAgent, BiasReport

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    job_title: str
    total_candidates: int
    ranked_results: list[ScoringResult] = field(default_factory=list)
    bias_reports: list[BiasReport] = field(default_factory=list)
    outreach_log: list[dict] = field(default_factory=list)
    profiles: list[CandidateProfile] = field(default_factory=list)
    flagged_for_review: int = 0
    shortlisted_count: int = 0


class PipelineOrchestrator:
    """
    Coordinates Agent 1 → Agent 2 → Agent 4 → Agent 3 in sequence.
    Agents 2 & 4 run concurrently after parsing.
    """

    def __init__(
        self,
        anthropic_api_key: str,
        sendgrid_api_key: str,
        from_email: str,
        interviewer_email: str = "hr@company.com",
        google_credentials=None,
        top_n: int = 10
    ):
        self.parser = ResumeParserAgent(api_key=anthropic_api_key)
        self.scorer = SemanticScorerAgent(api_key=anthropic_api_key)
        self.bias_detector = BiasDetectorAgent(api_key=anthropic_api_key)
        self.outreach = OutreachAgent(
            sendgrid_api_key=sendgrid_api_key,
            from_email=from_email,
            google_credentials=google_credentials,
            interviewer_email=interviewer_email,
        )
        self.top_n = top_n

    async def run_pipeline(
        self,
        resume_items: list[dict],
        jd_text: str,
        job_title: str,
        send_outreach: bool = True
    ) -> PipelineResult:
        """
        Full pipeline:
          1. Parse all resumes (batch, concurrent)
          2. Score all candidates against JD (concurrent)
          3. Run bias detection (concurrent)
          4. Send outreach to top-N (concurrent emails, sequential scheduling)

        resume_items format:
          [{"type": "pdf"|"text"|"linkedin"|"whatsapp", "data": ..., "candidate_id": str}]
        """
        logger.info(f"Pipeline started — {len(resume_items)} candidates, job: {job_title}")

        # ── Step 1: Parse ──────────────────────
        logger.info("Step 1: Parsing resumes...")
        profiles: list[CandidateProfile] = await self.parser.parse_batch(resume_items)
        logger.info(f"  Parsed {len(profiles)} profiles")

        # ── Step 2: Score ──────────────────────
        logger.info("Step 2: Scoring candidates...")
        ranked: list[ScoringResult] = await self.scorer.score_batch(profiles, jd_text)
        logger.info(f"  Scored {len(ranked)} candidates. Top score: {ranked[0].final_score:.1f}")

        # ── Step 3: Bias Detection ─────────────
        logger.info("Step 3: Running bias detection...")
        profile_map = {p.candidate_id: p for p in profiles}
        pairs = [(profile_map[r.candidate_id], r) for r in ranked]
        bias_reports: list[BiasReport] = await self.bias_detector.analyse_pool(pairs)
        flagged = sum(1 for b in bias_reports if b.requires_human_review)
        logger.info(f"  Bias check complete. {flagged} flagged for human review.")

        # ── Step 4: Outreach ───────────────────
        outreach_log = []
        if send_outreach:
            logger.info(f"Step 4: Sending outreach to top {self.top_n}...")
            # Filter out flagged candidates from auto-outreach
            safe_pairs = [
                p for p in pairs
                if not any(b.candidate_id == p[1].candidate_id and b.requires_human_review
                           for b in bias_reports)
            ]
            outreach_log = await self.outreach.process_shortlist(safe_pairs, job_title, self.top_n)
            logger.info(f"  Outreach complete for {len(outreach_log)} candidates")

        result = PipelineResult(
            job_title=job_title,
            total_candidates=len(profiles),
            ranked_results=ranked,
            bias_reports=bias_reports,
            outreach_log=outreach_log,
            profiles=profiles,
            flagged_for_review=flagged,
            shortlisted_count=min(self.top_n, len(ranked))
        )

        logger.info(
            f"Pipeline complete — shortlisted {result.shortlisted_count}/{result.total_candidates}, "
            f"flagged {result.flagged_for_review} for review"
        )
        return result