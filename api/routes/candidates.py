"""Candidate endpoints — parse and retrieve candidate profiles."""

from fastapi import APIRouter, UploadFile, File, HTTPException
from agents.agent1_parser import ResumeParserAgent
from config.settings import Settings
import uuid

router = APIRouter()
settings = Settings()


@router.post("/parse/pdf", summary="Parse a PDF resume")
async def parse_pdf_resume(file: UploadFile = File(...)):
    """Upload a PDF resume and get a structured candidate profile."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    pdf_bytes = await file.read()
    candidate_id = str(uuid.uuid4())

    agent = ResumeParserAgent(api_key=settings.anthropic_api_key)
    profile = await agent.parse_pdf(pdf_bytes, candidate_id)
    return profile.model_dump()


@router.post("/parse/text", summary="Parse a plain-text resume")
async def parse_text_resume(text: str, source: str = "text"):
    """Submit resume as plain text and get a structured candidate profile."""
    candidate_id = str(uuid.uuid4())
    agent = ResumeParserAgent(api_key=settings.anthropic_api_key)

    if source == "whatsapp":
        profile = await agent.parse_whatsapp(text, candidate_id)
    else:
        profile = await agent.parse_text(text, candidate_id)

    return profile.model_dump()