"""
Agent 2: Semantic Scorer
========================
Scores each CandidateProfile against a Job Description using:
  1. Sentence-transformer embeddings (cosine similarity)
  2. LLM-based multi-criteria reasoning
  3. Weighted aggregation into a final score

Scoring Criteria & Weights:
  - Skills Match      : 35%
  - Experience Match  : 30%
  - Impact/Achievements: 20%
  - Education         : 10%
  - Culture Fit       : 5%
"""

import json
import asyncio
import logging
from typing import Optional
from dataclasses import dataclass, field, asdict

import numpy as np
from anthropic import AsyncAnthropic
from sentence_transformers import SentenceTransformer

from agents.agent1_parser import CandidateProfile

logger = logging.getLogger(__name__)

WEIGHTS = {
    "skills": 0.35,
    "experience": 0.30,
    "impact": 0.20,
    "education": 0.10,
    "culture_fit": 0.05,
}


@dataclass
class CriterionScore:
    name: str
    score: float          # 0–100
    weight: float
    weighted: float
    justification: str


@dataclass
class ScoringResult:
    candidate_id: str
    full_name: str
    final_score: float          # 0–100
    percentile: float = 0.0     # set after ranking full pool
    criteria: list[CriterionScore] = field(default_factory=list)
    embedding_similarity: float = 0.0
    top_reasons: list[str] = field(default_factory=list)
    concerns: list[str] = field(default_factory=list)
    rank: int = 0

    def to_dict(self):
        d = asdict(self)
        d["criteria"] = [asdict(c) for c in self.criteria]
        return d


class SemanticScorerAgent:
    """
    Agent 2: Scores and ranks candidates against a JD.
    Uses embeddings for fast similarity, LLM for deep reasoning.
    """

    SYSTEM_PROMPT = """You are an expert technical recruiter. Score this candidate against the job description.
Return ONLY a JSON object with these exact keys:
{
  "skills_score": integer 0-100,
  "skills_justification": "string",
  "experience_score": integer 0-100,
  "experience_justification": "string",
  "impact_score": integer 0-100,
  "impact_justification": "string",
  "education_score": integer 0-100,
  "education_justification": "string",
  "culture_fit_score": integer 0-100,
  "culture_fit_justification": "string",
  "top_reasons": ["reason1", "reason2", "reason3"],
  "concerns": ["concern1", "concern2"]
}
Be objective. Base scores only on evidence in the resume. No hallucination."""

    def __init__(self, api_key: Optional[str] = None, embedding_model: str = "all-MiniLM-L6-v2"):
        self.client = AsyncAnthropic(api_key=api_key)
        self.model = "claude-sonnet-4-6"
        self.embedder = SentenceTransformer(embedding_model)
        self._jd_embedding: Optional[np.ndarray] = None

    # ── Embedding Helpers ──────────────────────

    def embed(self, text: str) -> np.ndarray:
        return self.embedder.encode(text, normalize_embeddings=True)

    def cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))

    def set_jd_embedding(self, jd_text: str):
        """Pre-compute JD embedding once before scoring batch."""
        self._jd_embedding = self.embed(jd_text)
        logger.info("JD embedding computed.")

    def _profile_to_text(self, profile: CandidateProfile) -> str:
        """Convert structured profile back to rich text for embedding."""
        parts = [f"Name: {profile.full_name}"]
        if profile.summary:
            parts.append(f"Summary: {profile.summary}")
        if profile.skills:
            parts.append("Skills: " + ", ".join(profile.skills))
        for exp in profile.experience:
            parts.append(f"{exp.title} at {exp.company} ({exp.start_date}–{exp.end_date}): {exp.description}")
        for edu in profile.education:
            parts.append(f"{edu.degree} in {edu.field} from {edu.institution}")
        return "\n".join(parts)

    # ── LLM Scoring ──────────────────────────

    async def _llm_score(self, profile: CandidateProfile, jd_text: str) -> dict:
        profile_text = self._profile_to_text(profile)
        user_msg = f"""JOB DESCRIPTION:
{jd_text}

CANDIDATE RESUME:
{profile_text}"""
        response = await self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=self.SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}]
        )
        raw = response.content[0].text.strip()
        import re
        raw = re.sub(r"^```json\s*|```$", "", raw, flags=re.MULTILINE).strip()
        return json.loads(raw)

    # ── Main Score Method ──────────────────────

    async def score(self, profile: CandidateProfile, jd_text: str) -> ScoringResult:
        """Score a single candidate against a JD."""
        # Embedding similarity (fast, cheap)
        if self._jd_embedding is None:
            self.set_jd_embedding(jd_text)
        profile_text = self._profile_to_text(profile)
        profile_emb = self.embed(profile_text)
        emb_sim = self.cosine_similarity(self._jd_embedding, profile_emb)

        # LLM scoring (deep, expensive — done only for all candidates in this demo)
        llm_data = await self._llm_score(profile, jd_text)

        criteria = [
            CriterionScore(
                name="Skills Match",
                score=llm_data["skills_score"],
                weight=WEIGHTS["skills"],
                weighted=llm_data["skills_score"] * WEIGHTS["skills"],
                justification=llm_data["skills_justification"]
            ),
            CriterionScore(
                name="Experience Match",
                score=llm_data["experience_score"],
                weight=WEIGHTS["experience"],
                weighted=llm_data["experience_score"] * WEIGHTS["experience"],
                justification=llm_data["experience_justification"]
            ),
            CriterionScore(
                name="Impact & Achievements",
                score=llm_data["impact_score"],
                weight=WEIGHTS["impact"],
                weighted=llm_data["impact_score"] * WEIGHTS["impact"],
                justification=llm_data["impact_justification"]
            ),
            CriterionScore(
                name="Education",
                score=llm_data["education_score"],
                weight=WEIGHTS["education"],
                weighted=llm_data["education_score"] * WEIGHTS["education"],
                justification=llm_data["education_justification"]
            ),
            CriterionScore(
                name="Culture Fit",
                score=llm_data["culture_fit_score"],
                weight=WEIGHTS["culture_fit"],
                weighted=llm_data["culture_fit_score"] * WEIGHTS["culture_fit"],
                justification=llm_data["culture_fit_justification"]
            ),
        ]

        # Blend embedding similarity (20%) + LLM score (80%)
        llm_final = sum(c.weighted for c in criteria)
        final_score = round(0.80 * llm_final + 0.20 * emb_sim * 100, 2)

        return ScoringResult(
            candidate_id=profile.candidate_id,
            full_name=profile.full_name,
            final_score=final_score,
            criteria=criteria,
            embedding_similarity=round(emb_sim, 4),
            top_reasons=llm_data.get("top_reasons", []),
            concerns=llm_data.get("concerns", []),
        )

    async def score_batch(self, profiles: list[CandidateProfile], jd_text: str) -> list[ScoringResult]:
        """Score all candidates concurrently, then rank & assign percentiles."""
        self.set_jd_embedding(jd_text)
        tasks = [self.score(p, jd_text) for p in profiles]
        results = await asyncio.gather(*tasks)

        # Rank by final_score descending
        ranked = sorted(results, key=lambda r: r.final_score, reverse=True)
        n = len(ranked)
        for i, r in enumerate(ranked):
            r.rank = i + 1
            r.percentile = round((n - i) / n * 100, 1)

        logger.info(f"Scored & ranked {n} candidates. Top: {ranked[0].full_name} ({ranked[0].final_score})")
        return ranked