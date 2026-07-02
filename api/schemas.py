"""Pydantic schemas for API request/response models."""

from pydantic import BaseModel, Field
from typing import Optional


class JobDescriptionRequest(BaseModel):
    job_title: str = Field(..., example="Senior Backend Engineer")
    jd_text: str = Field(..., example="We are looking for a Python engineer with 5+ years...")
    top_n: int = Field(default=10, ge=1, le=50)
    send_outreach: bool = Field(default=False)


class ResumeTextRequest(BaseModel):
    candidate_id: str
    resume_text: str
    source: str = Field(default="text", pattern="^(text|whatsapp)$")


class PipelineRunRequest(BaseModel):
    job_title: str
    jd_text: str
    resume_texts: list[ResumeTextRequest]
    top_n: int = Field(default=10)
    send_outreach: bool = Field(default=False)


class CriterionScoreResponse(BaseModel):
    name: str
    score: float
    weight: float
    weighted: float
    justification: str


class CandidateRankResponse(BaseModel):
    candidate_id: str
    full_name: str
    rank: int
    final_score: float
    percentile: float
    embedding_similarity: float
    top_reasons: list[str]
    concerns: list[str]
    criteria: list[CriterionScoreResponse]


class BiasFlagResponse(BaseModel):
    flag_type: str
    severity: str
    description: str
    recommendation: str


class BiasReportResponse(BaseModel):
    candidate_id: str
    full_name: str
    flags: list[BiasFlagResponse]
    requires_human_review: bool
    original_score: Optional[float]
    adjusted_score: Optional[float]
    audit_note: str


class PipelineResultResponse(BaseModel):
    job_title: str
    total_candidates: int
    shortlisted_count: int
    flagged_for_review: int
    ranked_results: list[CandidateRankResponse]
    bias_reports: list[BiasReportResponse]
    outreach_log: list[dict]