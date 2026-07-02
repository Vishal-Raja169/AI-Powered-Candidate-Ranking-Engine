"""Job Description endpoints."""

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()

# In production this would be backed by PostgreSQL
_jd_store: dict[str, dict] = {}


class JDCreateRequest(BaseModel):
    job_title: str
    jd_text: str
    department: str = ""
    location: str = ""


@router.post("/", summary="Create a Job Description")
async def create_jd(request: JDCreateRequest):
    import uuid
    jd_id = str(uuid.uuid4())
    _jd_store[jd_id] = {
        "jd_id": jd_id,
        "job_title": request.job_title,
        "jd_text": request.jd_text,
        "department": request.department,
        "location": request.location,
    }
    return _jd_store[jd_id]


@router.get("/{jd_id}", summary="Get a Job Description")
async def get_jd(jd_id: str):
    if jd_id not in _jd_store:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="JD not found")
    return _jd_store[jd_id]


@router.get("/", summary="List all Job Descriptions")
async def list_jds():
    return list(_jd_store.values())
