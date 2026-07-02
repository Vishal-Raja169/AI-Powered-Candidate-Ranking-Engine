"""
Agent 3: Outreach Agent
=======================
Automatically:
  1. Sends personalised shortlisting emails via SendGrid
  2. Schedules interviews via Google Calendar API
  3. Sends calendar invites to both candidate and interviewer
"""

import logging
import asyncio
from datetime import datetime, timedelta
from typing import Optional

import httpx
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

from agents.agent1_parser import CandidateProfile
from agents.agent2_scorer import ScoringResult

logger = logging.getLogger(__name__)


class OutreachAgent:
    """
    Agent 3: Handles automated candidate communication and scheduling.
    """

    def __init__(
        self,
        sendgrid_api_key: str,
        from_email: str,
        google_credentials: Optional[Credentials] = None,
        interviewer_email: str = "hr@company.com",
        calendar_id: str = "primary",
    ):
        self.sendgrid_key = sendgrid_api_key
        self.from_email = from_email
        self.google_creds = google_credentials
        self.interviewer_email = interviewer_email
        self.calendar_id = calendar_id

    # ── Email ──────────────────────────────────

    def _build_email_body(self, profile: CandidateProfile, result: ScoringResult, job_title: str) -> str:
        top_reasons = "\n".join(f"  • {r}" for r in result.top_reasons[:3])
        return f"""Dear {profile.full_name},

Congratulations! After reviewing your application for the position of {job_title}, 
we are pleased to inform you that you have been shortlisted for the next stage 
of our selection process.

Your profile stood out because:
{top_reasons}

Our team will reach out within 24 hours to confirm your interview slot.

Best regards,
Redrob AI Hiring Team
"""

    async def send_shortlist_email(
        self,
        profile: CandidateProfile,
        result: ScoringResult,
        job_title: str
    ) -> bool:
        """Send a shortlisting email to the candidate via SendGrid."""
        if not profile.email:
            logger.warning(f"No email for candidate {profile.candidate_id} — skipping email")
            return False

        payload = {
            "personalizations": [
                {"to": [{"email": profile.email, "name": profile.full_name}]}
            ],
            "from": {"email": self.from_email, "name": "Redrob AI Hiring"},
            "subject": f"You've been shortlisted — {job_title}",
            "content": [
                {"type": "text/plain", "value": self._build_email_body(profile, result, job_title)}
            ]
        }

        async with httpx.AsyncClient() as client:
            resp = await client.post(
                "https://api.sendgrid.com/v3/mail/send",
                json=payload,
                headers={
                    "Authorization": f"Bearer {self.sendgrid_key}",
                    "Content-Type": "application/json"
                },
                timeout=15
            )

        if resp.status_code in (200, 202):
            logger.info(f"Email sent to {profile.email}")
            return True
        else:
            logger.error(f"SendGrid error {resp.status_code}: {resp.text}")
            return False

    # ── Calendar ──────────────────────────────

    def _next_available_slot(self, offset_days: int = 3) -> tuple[str, str]:
        """Generate next available interview slot (simple: 3 days from now, 10 AM)."""
        start = datetime.utcnow().replace(hour=10, minute=0, second=0, microsecond=0)
        start += timedelta(days=offset_days)
        end = start + timedelta(hours=1)
        fmt = "%Y-%m-%dT%H:%M:%S"
        return start.strftime(fmt), end.strftime(fmt)

    def schedule_interview(
        self,
        profile: CandidateProfile,
        job_title: str,
        offset_days: int = 3
    ) -> Optional[str]:
        """
        Create a Google Calendar event and return the event URL.
        Requires google_credentials to be set.
        """
        if not self.google_creds:
            logger.warning("No Google credentials provided — skipping calendar scheduling")
            return None

        start_str, end_str = self._next_available_slot(offset_days)

        service = build("calendar", "v3", credentials=self.google_creds)

        event = {
            "summary": f"Interview: {profile.full_name} — {job_title}",
            "description": (
                f"Candidate: {profile.full_name}\n"
                f"Email: {profile.email or 'N/A'}\n"
                f"Phone: {profile.phone or 'N/A'}\n"
                f"Role: {job_title}\n"
                "Scheduled by Redrob AI Multi-Agent Pipeline"
            ),
            "start": {"dateTime": start_str, "timeZone": "Asia/Kolkata"},
            "end": {"dateTime": end_str, "timeZone": "Asia/Kolkata"},
            "attendees": [
                {"email": self.interviewer_email},
                *([{"email": profile.email}] if profile.email else [])
            ],
            "reminders": {
                "useDefault": False,
                "overrides": [
                    {"method": "email", "minutes": 24 * 60},
                    {"method": "popup", "minutes": 30},
                ]
            }
        }

        created = service.events().insert(
            calendarId=self.calendar_id,
            body=event,
            sendUpdates="all"
        ).execute()

        event_link = created.get("htmlLink", "")
        logger.info(f"Interview scheduled for {profile.full_name}: {event_link}")
        return event_link

    # ── Batch Outreach ────────────────────────

    async def process_shortlist(
        self,
        shortlist: list[tuple[CandidateProfile, ScoringResult]],
        job_title: str,
        top_n: int = 10
    ) -> list[dict]:
        """
        For the top-N candidates:
          1. Send shortlisting email
          2. Schedule interview
        Returns outreach log.
        """
        log = []
        for i, (profile, result) in enumerate(shortlist[:top_n]):
            email_sent = await self.send_shortlist_email(profile, result, job_title)
            calendar_link = self.schedule_interview(profile, job_title, offset_days=3 + i)

            log.append({
                "candidate_id": profile.candidate_id,
                "name": profile.full_name,
                "rank": result.rank,
                "email_sent": email_sent,
                "interview_scheduled": calendar_link is not None,
                "calendar_link": calendar_link,
            })

        logger.info(f"Outreach complete: {len(log)} candidates contacted")
        return log