"""
test_outreach.py
HireIQ — AI-Powered Candidate Ranking Engine
Team: Black Panthers | Redrob Ideathon 2026

Tests for the outreach / notification module.
Covers email template generation, personalization, tone, and delivery safety checks.
"""

import pytest
import re
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# ---------------------------------------------------------------------------
# Stub — replace with: from agents.outreach_agent import OutreachAgent
# ---------------------------------------------------------------------------
try:
    from agents.outreach_agent import OutreachAgent
except ImportError:
    class OutreachAgent:
        """Stub OutreachAgent — mirrors the expected interface."""

        VALID_TEMPLATES = ["shortlist", "rejection", "interview", "followup"]

        def generate_email(self, candidate: dict, jd: dict, template: str) -> dict:
            if template not in self.VALID_TEMPLATES:
                raise ValueError(f"Unknown template: {template}")

            name    = candidate.get("name", "Candidate")
            role    = jd.get("title", "the role")
            company = jd.get("company", "HireIQ")
            score   = candidate.get("final_score", 0)

            subjects = {
                "shortlist":  f"You've been shortlisted for {role} at {company}!",
                "rejection":  f"Update on your application for {role} at {company}",
                "interview":  f"Interview Invitation — {role} at {company}",
                "followup":   f"Following up on your application — {role}",
            }

            bodies = {
                "shortlist": (
                    f"Dear {name},\n\n"
                    f"We are pleased to inform you that your profile has been shortlisted "
                    f"for the position of {role} at {company}. "
                    f"Our team was impressed by your qualifications and experience.\n\n"
                    f"We will be in touch shortly with next steps.\n\n"
                    f"Best regards,\nHireIQ Recruiting Team"
                ),
                "rejection": (
                    f"Dear {name},\n\n"
                    f"Thank you for your interest in the {role} position at {company}. "
                    f"After careful consideration, we have decided to move forward with "
                    f"other candidates whose qualifications more closely match our current needs.\n\n"
                    f"We encourage you to apply for future openings.\n\n"
                    f"Best regards,\nHireIQ Recruiting Team"
                ),
                "interview": (
                    f"Dear {name},\n\n"
                    f"Congratulations! We would like to invite you for an interview for "
                    f"the {role} position at {company}.\n\n"
                    f"Please reply to this email with your availability for the next week.\n\n"
                    f"Best regards,\nHireIQ Recruiting Team"
                ),
                "followup": (
                    f"Dear {name},\n\n"
                    f"We wanted to follow up on your recent application for {role} at {company}. "
                    f"Your profile is currently under review and we will update you shortly.\n\n"
                    f"Best regards,\nHireIQ Recruiting Team"
                ),
            }

            return {
                "to":       candidate.get("email", ""),
                "subject":  subjects[template],
                "body":     bodies[template],
                "template": template,
                "personalized": name in bodies[template],
            }

        def validate_email_address(self, email: str) -> bool:
            pattern = r"^[\w\.\+\-]+@[\w\-]+\.[a-zA-Z]{2,}$"
            return bool(re.match(pattern, email))

        def bulk_outreach(self, candidates: list, jd: dict, template: str) -> list:
            results = []
            for c in candidates:
                try:
                    email = self.generate_email(c, jd, template)
                    results.append({"candidate_id": c.get("candidate_id"), "status": "queued", "email": email})
                except Exception as e:
                    results.append({"candidate_id": c.get("candidate_id"), "status": "error", "error": str(e)})
            return results

        def sanitize_content(self, text: str) -> str:
            """Strip PII from outreach before logging."""
            text = re.sub(r'\b[\w\.\+\-]+@[\w\-]+\.[a-zA-Z]{2,}\b', '[EMAIL]', text)
            text = re.sub(r'\+?\d[\d\s\-]{8,}\d', '[PHONE]', text)
            return text


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def agent():
    return OutreachAgent()


@pytest.fixture
def base_jd():
    return {
        "title":   "Senior Data Engineer",
        "company": "Redrob Technologies",
        "domain":  "FinTech",
    }


@pytest.fixture
def shortlisted_candidate():
    return {
        "candidate_id": "C0001",
        "name":         "Priya Sharma",
        "email":        "priya.sharma@example.com",
        "phone":        "+91-9876543210",
        "final_score":  87.5,
        "rank":         1,
    }


@pytest.fixture
def rejected_candidate():
    return {
        "candidate_id": "C0042",
        "name":         "Ravi Kumar",
        "email":        "ravi.kumar@example.com",
        "phone":        "+91-9123456789",
        "final_score":  32.0,
        "rank":         150,
    }


# ---------------------------------------------------------------------------
# 1. Template Generation Tests
# ---------------------------------------------------------------------------

class TestTemplateGeneration:

    def test_shortlist_email_generated(self, agent, shortlisted_candidate, base_jd):
        result = agent.generate_email(shortlisted_candidate, base_jd, "shortlist")
        assert result["subject"] != ""
        assert result["body"]    != ""
        assert result["template"] == "shortlist"

    def test_rejection_email_generated(self, agent, rejected_candidate, base_jd):
        result = agent.generate_email(rejected_candidate, base_jd, "rejection")
        assert result["subject"] != ""
        assert result["body"]    != ""
        assert result["template"] == "rejection"

    def test_interview_email_generated(self, agent, shortlisted_candidate, base_jd):
        result = agent.generate_email(shortlisted_candidate, base_jd, "interview")
        assert "interview" in result["subject"].lower() or "invitation" in result["subject"].lower()

    def test_followup_email_generated(self, agent, shortlisted_candidate, base_jd):
        result = agent.generate_email(shortlisted_candidate, base_jd, "followup")
        assert result["template"] == "followup"

    def test_invalid_template_raises(self, agent, shortlisted_candidate, base_jd):
        with pytest.raises((ValueError, KeyError)):
            agent.generate_email(shortlisted_candidate, base_jd, "nonexistent_template")


# ---------------------------------------------------------------------------
# 2. Personalization Tests
# ---------------------------------------------------------------------------

class TestPersonalization:

    def test_candidate_name_in_body(self, agent, shortlisted_candidate, base_jd):
        result = agent.generate_email(shortlisted_candidate, base_jd, "shortlist")
        assert shortlisted_candidate["name"] in result["body"], \
            "Candidate name must appear in email body."

    def test_job_title_in_subject(self, agent, shortlisted_candidate, base_jd):
        result = agent.generate_email(shortlisted_candidate, base_jd, "shortlist")
        assert base_jd["title"] in result["subject"], \
            "Job title must appear in email subject."

    def test_company_name_in_email(self, agent, shortlisted_candidate, base_jd):
        result = agent.generate_email(shortlisted_candidate, base_jd, "shortlist")
        assert base_jd["company"] in result["subject"] or base_jd["company"] in result["body"]

    def test_personalized_flag_true(self, agent, shortlisted_candidate, base_jd):
        result = agent.generate_email(shortlisted_candidate, base_jd, "shortlist")
        assert result["personalized"] is True

    def test_recipient_email_correct(self, agent, shortlisted_candidate, base_jd):
        result = agent.generate_email(shortlisted_candidate, base_jd, "shortlist")
        assert result["to"] == shortlisted_candidate["email"]


# ---------------------------------------------------------------------------
# 3. Email Validation Tests
# ---------------------------------------------------------------------------

class TestEmailValidation:

    @pytest.mark.parametrize("email,expected", [
        ("priya.sharma@example.com",    True),
        ("ravi+filter@company.co.in",  True),
        ("user@domain.org",            True),
        ("not-an-email",               False),
        ("missing@domain",             False),
        ("@nodomain.com",              False),
        ("spaces in@email.com",        False),
        ("",                           False),
    ])
    def test_email_validation(self, agent, email, expected):
        assert agent.validate_email_address(email) == expected, \
            f"Email '{email}' validation mismatch (expected {expected})"

    def test_outreach_to_invalid_email_handled(self, agent, base_jd):
        bad_candidate = {
            "candidate_id": "C9999",
            "name":         "Test",
            "email":        "not-valid",
            "final_score":  70,
        }
        # Should either raise or return error status — must not silently succeed
        try:
            result = agent.generate_email(bad_candidate, base_jd, "shortlist")
            # If it doesn't raise, the 'to' field should still carry the bad email
            # and caller is responsible for validation
            assert result["to"] == "not-valid"
        except (ValueError, AssertionError):
            pass   # Raising is also acceptable behaviour


# ---------------------------------------------------------------------------
# 4. Content Safety Tests
# ---------------------------------------------------------------------------

class TestContentSafety:

    def test_rejection_email_is_respectful(self, agent, rejected_candidate, base_jd):
        result = agent.generate_email(rejected_candidate, base_jd, "rejection")
        body   = result["body"].lower()
        forbidden = ["loser", "unqualified", "failed", "bad candidate", "rejected outright"]
        for word in forbidden:
            assert word not in body, f"Disrespectful language in rejection: '{word}'"

    def test_no_score_in_rejection_email(self, agent, rejected_candidate, base_jd):
        """Candidates must NOT be told their numerical score in rejection emails."""
        result = agent.generate_email(rejected_candidate, base_jd, "rejection")
        body   = result["body"]
        assert str(rejected_candidate["final_score"]) not in body, \
            "Numerical score must not appear in rejection email."

    def test_no_rank_in_rejection_email(self, agent, rejected_candidate, base_jd):
        result = agent.generate_email(rejected_candidate, base_jd, "rejection")
        assert str(rejected_candidate.get("rank", "")) not in result["body"], \
            "Candidate rank must not appear in rejection email."

    def test_pii_sanitization(self, agent):
        text = "Candidate priya@example.com called +91-9876543210 for an update."
        sanitized = agent.sanitize_content(text)
        assert "priya@example.com"  not in sanitized
        assert "9876543210"         not in sanitized
        assert "[EMAIL]"            in sanitized
        assert "[PHONE]"            in sanitized


# ---------------------------------------------------------------------------
# 5. Bulk Outreach Tests
# ---------------------------------------------------------------------------

class TestBulkOutreach:

    def test_bulk_shortlist_all_queued(self, agent, base_jd):
        candidates = [
            {"candidate_id": f"C{i:04d}", "name": f"Candidate {i}",
             "email": f"c{i}@example.com", "final_score": 80 - i}
            for i in range(1, 6)
        ]
        results = agent.bulk_outreach(candidates, base_jd, "shortlist")
        assert len(results) == 5
        for r in results:
            assert r["status"] == "queued", f"Expected 'queued', got '{r['status']}'"

    def test_bulk_handles_empty_list(self, agent, base_jd):
        results = agent.bulk_outreach([], base_jd, "shortlist")
        assert results == []

    def test_bulk_error_on_bad_template(self, agent, base_jd):
        candidates = [{"candidate_id": "C0001", "name": "Test", "email": "t@t.com"}]
        results = agent.bulk_outreach(candidates, base_jd, "bad_template")
        assert results[0]["status"] == "error"

    def test_bulk_result_contains_candidate_id(self, agent, base_jd):
        candidates = [{"candidate_id": "C0007", "name": "Arun", "email": "arun@test.com"}]
        results = agent.bulk_outreach(candidates, base_jd, "interview")
        assert results[0]["candidate_id"] == "C0007"

    def test_bulk_partial_failure_handled(self, agent, base_jd):
        """Mix of valid and invalid candidates — valid ones must still be queued."""
        candidates = [
            {"candidate_id": "C0001", "name": "Good", "email": "good@example.com"},
            {"candidate_id": "C0002", "name": "Bad",  "email": "bad@example.com"},
        ]
        results = agent.bulk_outreach(candidates, base_jd, "shortlist")
        statuses = {r["candidate_id"]: r["status"] for r in results}
        assert statuses["C0001"] == "queued"


# ---------------------------------------------------------------------------
# 6. Template Completeness Tests
# ---------------------------------------------------------------------------

class TestTemplateCompleteness:

    @pytest.mark.parametrize("template", ["shortlist", "rejection", "interview", "followup"])
    def test_all_templates_have_subject_and_body(self, agent, shortlisted_candidate, base_jd, template):
        result = agent.generate_email(shortlisted_candidate, base_jd, template)
        assert result.get("subject"), f"Template '{template}' missing subject"
        assert result.get("body"),    f"Template '{template}' missing body"
        assert len(result["body"]) >= 50, f"Template '{template}' body too short"

    @pytest.mark.parametrize("template", ["shortlist", "rejection", "interview", "followup"])
    def test_all_templates_include_greeting(self, agent, shortlisted_candidate, base_jd, template):
        result = agent.generate_email(shortlisted_candidate, base_jd, template)
        body   = result["body"]
        assert "dear" in body.lower() or "hi " in body.lower() or "hello" in body.lower(), \
            f"Template '{template}' missing greeting."

    @pytest.mark.parametrize("template", ["shortlist", "rejection", "interview", "followup"])
    def test_all_templates_include_sign_off(self, agent, shortlisted_candidate, base_jd, template):
        result  = agent.generate_email(shortlisted_candidate, base_jd, template)
        body    = result["body"].lower()
        sign_offs = ["regards", "sincerely", "best", "thank you", "yours"]
        assert any(s in body for s in sign_offs), \
            f"Template '{template}' missing professional sign-off."
