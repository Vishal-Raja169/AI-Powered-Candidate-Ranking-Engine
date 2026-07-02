"""
Agent 1: Resume Parser
======================
Ingests resumes from multiple sources (PDF, LinkedIn JSON, WhatsApp text forward),
normalises them into a structured CandidateProfile JSON.
"""

import re
import json
import asyncio
import logging
from pathlib import Path
from typing import Optional
from datetime import datetime

import fitz  # PyMuPDF
from anthropic import AsyncAnthropic
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Data Models
# ──────────────────────────────────────────────

class Experience(BaseModel):
    company: str
    title: str
    start_date: str
    end_date: Optional[str] = "Present"
    description: str
    years: float = 0.0


class Education(BaseModel):
    institution: str
    degree: str
    field: str
    year: Optional[str] = None


class CandidateProfile(BaseModel):
    candidate_id: str
    full_name: str
    email: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None
    summary: Optional[str] = None
    skills: list[str] = Field(default_factory=list)
    experience: list[Experience] = Field(default_factory=list)
    education: list[Education] = Field(default_factory=list)
    total_experience_years: float = 0.0
    source: str = "unknown"
    raw_text: str = ""
    parsed_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    completeness_score: float = 0.0
    parsing_confidence: float = 0.0


# ──────────────────────────────────────────────
# Parser Agent
# ──────────────────────────────────────────────

class ResumeParserAgent:
    """
    Agent 1: Extracts structured profiles from raw resume inputs.
    Supports PDF bytes, plain text, and LinkedIn JSON exports.
    """

    SYSTEM_PROMPT = """You are an expert resume parser. Extract structured information from the 
resume text provided and return ONLY a valid JSON object with these exact keys:
{
  "full_name": "string",
  "email": "string or null",
  "phone": "string or null",
  "location": "string or null",
  "summary": "string or null",
  "skills": ["list", "of", "skills"],
  "experience": [
    {
      "company": "string",
      "title": "string",
      "start_date": "YYYY-MM or YYYY",
      "end_date": "YYYY-MM or YYYY or Present",
      "description": "string",
      "years": float
    }
  ],
  "education": [
    {
      "institution": "string",
      "degree": "string",
      "field": "string",
      "year": "YYYY or null"
    }
  ],
  "total_experience_years": float,
  "parsing_confidence": float between 0 and 1
}
Return ONLY the JSON. No explanation, no markdown, no extra text."""

    def __init__(self, api_key: Optional[str] = None):
        self.client = AsyncAnthropic(api_key=api_key)
        self.model = "claude-sonnet-4-6"

    # ── Source Handlers ──────────────────────────

    def extract_text_from_pdf(self, pdf_bytes: bytes) -> str:
        """Extract raw text from a PDF file using PyMuPDF."""
        text = ""
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            for page in doc:
                text += page.get_text()
        return text.strip()

    def extract_text_from_linkedin(self, linkedin_json: dict) -> str:
        """Convert LinkedIn JSON export to plain text for parsing."""
        parts = []
        if name := linkedin_json.get("firstName", "") + " " + linkedin_json.get("lastName", ""):
            parts.append(f"Name: {name.strip()}")
        if headline := linkedin_json.get("headline"):
            parts.append(f"Headline: {headline}")
        if summary := linkedin_json.get("summary"):
            parts.append(f"Summary: {summary}")

        if positions := linkedin_json.get("positions", {}).get("values", []):
            parts.append("Experience:")
            for pos in positions:
                title = pos.get("title", "")
                company = pos.get("company", {}).get("name", "")
                desc = pos.get("summary", "")
                parts.append(f"  {title} at {company}: {desc}")

        if skills := linkedin_json.get("skills", {}).get("values", []):
            skill_list = [s.get("skill", {}).get("name", "") for s in skills]
            parts.append("Skills: " + ", ".join(skill_list))

        return "\n".join(parts)

    def extract_text_from_whatsapp(self, raw_text: str) -> str:
        """Clean WhatsApp forwarded text (strip timestamps/sender info)."""
        # Remove WhatsApp header lines like "[12/06/24, 10:35 AM] John: "
        cleaned = re.sub(r"\[\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}.*?\]\s*\w+:\s*", "", raw_text)
        return cleaned.strip()

    # ── Core Parsing ──────────────────────────

    async def _call_llm(self, resume_text: str) -> dict:
        """Send resume text to Claude and get structured JSON back."""
        response = await self.client.messages.create(
            model=self.model,
            max_tokens=2048,
            system=self.SYSTEM_PROMPT,
            messages=[{"role": "user", "content": resume_text}]
        )
        raw = response.content[0].text.strip()
        # Strip any accidental markdown fences
        raw = re.sub(r"^```json\s*|```$", "", raw, flags=re.MULTILINE).strip()
        return json.loads(raw)

    def _compute_completeness(self, profile: CandidateProfile) -> float:
        """Score how complete a profile is (0–1)."""
        checks = [
            bool(profile.full_name),
            bool(profile.email),
            bool(profile.phone),
            bool(profile.location),
            bool(profile.summary),
            len(profile.skills) >= 3,
            len(profile.experience) >= 1,
            len(profile.education) >= 1,
            profile.total_experience_years > 0,
        ]
        return round(sum(checks) / len(checks), 2)

    async def parse_pdf(self, pdf_bytes: bytes, candidate_id: str) -> CandidateProfile:
        """Parse a PDF resume."""
        raw_text = self.extract_text_from_pdf(pdf_bytes)
        return await self._parse_text(raw_text, candidate_id, source="pdf")

    async def parse_linkedin(self, linkedin_json: dict, candidate_id: str) -> CandidateProfile:
        """Parse a LinkedIn JSON export."""
        raw_text = self.extract_text_from_linkedin(linkedin_json)
        return await self._parse_text(raw_text, candidate_id, source="linkedin")

    async def parse_whatsapp(self, raw_text: str, candidate_id: str) -> CandidateProfile:
        """Parse a WhatsApp-forwarded resume."""
        cleaned = self.extract_text_from_whatsapp(raw_text)
        return await self._parse_text(cleaned, candidate_id, source="whatsapp")

    async def parse_text(self, text: str, candidate_id: str) -> CandidateProfile:
        """Parse plain text resume."""
        return await self._parse_text(text, candidate_id, source="text")

    async def _parse_text(self, text: str, candidate_id: str, source: str) -> CandidateProfile:
        """Core method: call LLM, build CandidateProfile."""
        try:
            parsed = await self._call_llm(text)
        except Exception as e:
            logger.error(f"LLM parsing failed for {candidate_id}: {e}")
            raise

        exp_list = [Experience(**e) for e in parsed.get("experience", [])]
        edu_list = [Education(**e) for e in parsed.get("education", [])]

        profile = CandidateProfile(
            candidate_id=candidate_id,
            full_name=parsed.get("full_name", "Unknown"),
            email=parsed.get("email"),
            phone=parsed.get("phone"),
            location=parsed.get("location"),
            summary=parsed.get("summary"),
            skills=parsed.get("skills", []),
            experience=exp_list,
            education=edu_list,
            total_experience_years=parsed.get("total_experience_years", 0.0),
            source=source,
            raw_text=text,
            parsing_confidence=parsed.get("parsing_confidence", 0.8),
        )
        profile.completeness_score = self._compute_completeness(profile)
        logger.info(
            f"Parsed [{source}] {candidate_id}: "
            f"name={profile.full_name}, "
            f"completeness={profile.completeness_score}, "
            f"confidence={profile.parsing_confidence}"
        )
        return profile

    async def parse_batch(self, items: list[dict]) -> list[CandidateProfile]:
        """
        Parse a batch of resumes concurrently.
        Each item: {"type": "pdf"|"linkedin"|"whatsapp"|"text", "data": ..., "candidate_id": str}
        """
        tasks = []
        for item in items:
            t = item["type"]
            cid = item["candidate_id"]
            if t == "pdf":
                tasks.append(self.parse_pdf(item["data"], cid))
            elif t == "linkedin":
                tasks.append(self.parse_linkedin(item["data"], cid))
            elif t == "whatsapp":
                tasks.append(self.parse_whatsapp(item["data"], cid))
            else:
                tasks.append(self.parse_text(item["data"], cid))
        return await asyncio.gather(*tasks, return_exceptions=False)