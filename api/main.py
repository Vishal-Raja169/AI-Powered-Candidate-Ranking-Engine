"""
FastAPI Application Entry Point
================================
Multi-Agent Resume Screening Pipeline — REST API
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import candidates, jobs, pipeline

app = FastAPI(
    title="Multi-Agent Resume Screening Pipeline",
    description="AI-powered hiring pipeline by Team Black Panthers — Redrob AI Hackathon",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(candidates.router, prefix="/candidates", tags=["Candidates"])
app.include_router(jobs.router, prefix="/jobs", tags=["Jobs"])
app.include_router(pipeline.router, prefix="/pipeline", tags=["Pipeline"])


@app.get("/", tags=["Health"])
async def root():
    return {
        "status": "ok",
        "team": "Black Panthers",
        "leader": "Vishal Raja",
        "project": "Multi-Agent Resume Screening Pipeline",
        "hackathon": "India Runs by Redrob AI"
    }


@app.get("/health", tags=["Health"])
async def health():
    return {"status": "healthy"}