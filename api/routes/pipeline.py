"""Pipeline API routes — trigger the full 4-agent screening run."""

from fastapi import APIRouter, HTTPException
from api.schemas import PipelineRunRequest, PipelineResultResponse
from agents.orchestrator import PipelineOrchestrator
from config.settings import Settings

router = APIRouter()
settings = Settings()


@router.post("/run", response_model=PipelineResultResponse, summary="Run full screening pipeline")
async def run_pipeline(request: PipelineRunRequest):
    """
    Triggers the full multi-agent pipeline:
    1. Parse all submitted resumes
    2. Score against JD
    3. Bias detection
    4. Optional outreach to top-N candidates
    """
    if not request.resume_texts:
        raise HTTPException(status_code=400, detail="No resumes provided.")

    orchestrator = PipelineOrchestrator(
        anthropic_api_key=settings.anthropic_api_key,
        sendgrid_api_key=settings.sendgrid_api_key,
        from_email=settings.from_email,
        interviewer_email=settings.interviewer_email,
        top_n=request.top_n
    )

    resume_items = [
        {
            "type": r.source,
            "data": r.resume_text,
            "candidate_id": r.candidate_id
        }
        for r in request.resume_texts
    ]

    result = await orchestrator.run_pipeline(
        resume_items=resume_items,
        jd_text=request.jd_text,
        job_title=request.job_title,
        send_outreach=request.send_outreach
    )

    return PipelineResultResponse(
        job_title=result.job_title,
        total_candidates=result.total_candidates,
        shortlisted_count=result.shortlisted_count,
        flagged_for_review=result.flagged_for_review,
        ranked_results=[r.to_dict() for r in result.ranked_results],
        bias_reports=[b.to_dict() for b in result.bias_reports],
        outreach_log=result.outreach_log
    )