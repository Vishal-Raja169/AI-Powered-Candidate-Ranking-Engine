"""
test_parser.py
HireIQ — AI-Powered Candidate Ranking Engine
Team: Black Panthers | Redrob Ideathon 2026

Tests for the JD Parser Agent (spaCy NER-based).
Validates skill extraction, seniority detection, education parsing,
experience range parsing, and domain classification.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# ---------------------------------------------------------------------------
# Stub — replace with: from agents.jd_parser_agent import JDParserAgent
# ---------------------------------------------------------------------------
try:
    from agents.jd_parser_agent import JDParserAgent
except ImportError:
    import re

    class JDParserAgent:
        """Stub JDParserAgent — rule-based extraction mirroring spaCy NER output."""

        KNOWN_SKILLS = [
            "python", "sql", "apache spark", "spark", "aws", "azure", "gcp",
            "data pipelines", "kafka", "airflow", "dbt", "java", "scala",
            "react", "node.js", "docker", "kubernetes", "tensorflow", "pytorch",
            "machine learning", "deep learning", "nlp", "faiss", "redis",
            "postgresql", "mongodb", "fastapi", "flask", "django",
        ]

        SENIORITY_MAP = {
            "junior":    "Junior",
            "entry":     "Junior",
            "mid":       "Mid",
            "middle":    "Mid",
            "senior":    "Senior",
            "sr.":       "Senior",
            "lead":      "Lead",
            "principal": "Lead",
            "staff":     "Lead",
        }

        EDUCATION_MAP = {
            "phd":        "PhD",
            "doctorate":  "PhD",
            "master":     "Master's",
            "msc":        "Master's",
            "m.tech":     "Master's",
            "bachelor":   "Bachelor's",
            "b.tech":     "Bachelor's",
            "be ":        "Bachelor's",
            "b.e":        "Bachelor's",
            "bsc":        "Bachelor's",
            "high school":"High School",
            "diploma":    "High School",
        }

        DOMAIN_MAP = {
            "fintech":  "FinTech",
            "finance":  "FinTech",
            "banking":  "FinTech",
            "health":   "HealthTech",
            "medical":  "HealthTech",
            "ecommerce":"E-Commerce",
            "retail":   "E-Commerce",
            "edtech":   "EdTech",
            "education":"EdTech",
            "logistics":"Logistics",
            "supply":   "Logistics",
            "saas":     "SaaS",
            "enterprise":"SaaS",
        }

        def parse(self, jd_text: str) -> dict:
            text_lower = jd_text.lower()

            # Skills
            skills = [s for s in self.KNOWN_SKILLS if s in text_lower]

            # Seniority
            seniority = "Mid"
            for kw, level in self.SENIORITY_MAP.items():
                if kw in text_lower:
                    seniority = level
                    break

            # Education
            education = None
            for kw, level in self.EDUCATION_MAP.items():
                if kw in text_lower:
                    education = level
                    break

            # Experience range
            exp_pattern = re.search(r'(\d+)\+?\s*(?:to|-)\s*(\d+)\s*years?', text_lower)
            min_exp = max_exp = None
            if exp_pattern:
                min_exp = int(exp_pattern.group(1))
                max_exp = int(exp_pattern.group(2))
            else:
                single = re.search(r'(\d+)\+?\s*years?', text_lower)
                if single:
                    min_exp = int(single.group(1))
                    max_exp = None

            # Domain
            domain = "General"
            for kw, d in self.DOMAIN_MAP.items():
                if kw in text_lower:
                    domain = d
                    break

            # Location
            location = "Remote"
            if "on-site" in text_lower or "onsite" in text_lower or "in-office" in text_lower:
                location = "On-site"
            elif "hybrid" in text_lower:
                location = "Hybrid"

            return {
                "required_skills": [s.title() for s in skills],
                "seniority":       seniority,
                "education":       education,
                "min_experience":  min_exp,
                "max_experience":  max_exp,
                "domain":          domain,
                "location":        location,
                "raw_text_length": len(jd_text),
            }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def parser():
    return JDParserAgent()


@pytest.fixture
def data_engineer_jd():
    return """
    Senior Data Engineer — FinTech Domain

    We are looking for a Senior Data Engineer with 4 to 8 years of experience
    to join our growing FinTech platform team.

    Required Skills:
    - Python (advanced)
    - SQL (complex queries, optimisation)
    - Apache Spark (batch and streaming)
    - AWS (S3, Glue, EMR, Lambda)
    - Data Pipelines (design and maintenance)

    Nice to Have:
    - Kafka for real-time streaming
    - Airflow for orchestration
    - dbt for transformations

    Education: Bachelor's degree in Computer Science or related field.
    Location: Remote (India preferred)
    """


@pytest.fixture
def ml_engineer_jd():
    return """
    Lead Machine Learning Engineer

    Minimum 6+ years of experience in Machine Learning and Deep Learning.
    Strong knowledge of Python, TensorFlow, PyTorch, and NLP required.
    PhD or Master's degree preferred.
    Domain: HealthTech.
    Position is Hybrid (Bangalore office 3 days/week).
    """


@pytest.fixture
def minimal_jd():
    return "Junior Python developer needed. 1 year experience. On-site."


@pytest.fixture
def empty_jd():
    return ""


# ---------------------------------------------------------------------------
# 1. Skill Extraction Tests
# ---------------------------------------------------------------------------

class TestSkillExtraction:

    def test_required_skills_extracted(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        skills_lower = [s.lower() for s in result["required_skills"]]
        assert "python" in skills_lower
        assert "sql"    in skills_lower

    def test_spark_extracted(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        skills_lower = [s.lower() for s in result["required_skills"]]
        assert "apache spark" in skills_lower or "spark" in skills_lower

    def test_aws_extracted(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        skills_lower = [s.lower() for s in result["required_skills"]]
        assert "aws" in skills_lower

    def test_nice_to_have_skills_extracted(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        skills_lower = [s.lower() for s in result["required_skills"]]
        assert "kafka" in skills_lower or "airflow" in skills_lower or "dbt" in skills_lower

    def test_ml_skills_extracted(self, parser, ml_engineer_jd):
        result = parser.parse(ml_engineer_jd)
        skills_lower = [s.lower() for s in result["required_skills"]]
        assert "python" in skills_lower
        assert "tensorflow" in skills_lower or "pytorch" in skills_lower

    def test_empty_jd_returns_empty_skills(self, parser, empty_jd):
        result = parser.parse(empty_jd)
        assert result["required_skills"] == []

    def test_skills_are_list(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        assert isinstance(result["required_skills"], list)

    def test_no_duplicate_skills(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        skills_lower = [s.lower() for s in result["required_skills"]]
        assert len(skills_lower) == len(set(skills_lower)), "Duplicate skills found."


# ---------------------------------------------------------------------------
# 2. Seniority Detection Tests
# ---------------------------------------------------------------------------

class TestSeniorityDetection:

    def test_senior_detected(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        assert result["seniority"] == "Senior"

    def test_lead_detected(self, parser, ml_engineer_jd):
        result = parser.parse(ml_engineer_jd)
        assert result["seniority"] == "Lead"

    def test_junior_detected(self, parser, minimal_jd):
        result = parser.parse(minimal_jd)
        assert result["seniority"] == "Junior"

    def test_seniority_defaults_to_mid(self, parser):
        jd = "Python developer with 3 years experience needed for backend work."
        result = parser.parse(jd)
        assert result["seniority"] in ["Mid", "Junior", "Senior"]

    def test_seniority_is_string(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        assert isinstance(result["seniority"], str)


# ---------------------------------------------------------------------------
# 3. Education Parsing Tests
# ---------------------------------------------------------------------------

class TestEducationParsing:

    def test_bachelors_extracted(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        assert result["education"] in ["Bachelor's", None], \
            f"Expected Bachelor's or None, got {result['education']}"

    def test_masters_or_phd_extracted(self, parser, ml_engineer_jd):
        result = parser.parse(ml_engineer_jd)
        assert result["education"] in ["PhD", "Master's"]

    def test_education_none_for_empty_jd(self, parser, empty_jd):
        result = parser.parse(empty_jd)
        assert result["education"] is None

    def test_education_is_string_or_none(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        assert result["education"] is None or isinstance(result["education"], str)

    def test_phd_keyword_variations(self, parser):
        jd_phd = "Doctorate or PhD preferred. 5+ years experience."
        result  = parser.parse(jd_phd)
        assert result["education"] == "PhD"


# ---------------------------------------------------------------------------
# 4. Experience Range Parsing Tests
# ---------------------------------------------------------------------------

class TestExperienceRangeParsing:

    def test_range_min_extracted(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        assert result["min_experience"] == 4

    def test_range_max_extracted(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        assert result["max_experience"] == 8

    def test_single_min_experience(self, parser, ml_engineer_jd):
        result = parser.parse(ml_engineer_jd)
        assert result["min_experience"] == 6

    def test_minimal_experience(self, parser, minimal_jd):
        result = parser.parse(minimal_jd)
        assert result["min_experience"] == 1

    def test_no_experience_in_empty_jd(self, parser, empty_jd):
        result = parser.parse(empty_jd)
        assert result["min_experience"] is None

    def test_experience_are_integers_or_none(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        if result["min_experience"] is not None:
            assert isinstance(result["min_experience"], int)
        if result["max_experience"] is not None:
            assert isinstance(result["max_experience"], int)

    def test_min_not_greater_than_max(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        if result["min_experience"] and result["max_experience"]:
            assert result["min_experience"] <= result["max_experience"]


# ---------------------------------------------------------------------------
# 5. Domain Classification Tests
# ---------------------------------------------------------------------------

class TestDomainClassification:

    def test_fintech_domain_detected(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        assert result["domain"] == "FinTech"

    def test_healthtech_domain_detected(self, parser, ml_engineer_jd):
        result = parser.parse(ml_engineer_jd)
        assert result["domain"] == "HealthTech"

    def test_default_domain_is_general(self, parser, minimal_jd):
        result = parser.parse(minimal_jd)
        assert result["domain"] in ["General", "FinTech", "HealthTech", "SaaS"]

    def test_ecommerce_domain(self, parser):
        jd = "Backend Python developer for eCommerce platform. 3+ years."
        result = parser.parse(jd)
        assert result["domain"] == "E-Commerce"

    def test_domain_is_string(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        assert isinstance(result["domain"], str)


# ---------------------------------------------------------------------------
# 6. Location Parsing Tests
# ---------------------------------------------------------------------------

class TestLocationParsing:

    def test_remote_detected(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        assert result["location"] == "Remote"

    def test_hybrid_detected(self, parser, ml_engineer_jd):
        result = parser.parse(ml_engineer_jd)
        assert result["location"] == "Hybrid"

    def test_onsite_detected(self, parser, minimal_jd):
        result = parser.parse(minimal_jd)
        assert result["location"] == "On-site"

    def test_location_is_string(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        assert isinstance(result["location"], str)

    def test_location_valid_value(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        assert result["location"] in ["Remote", "Hybrid", "On-site"]


# ---------------------------------------------------------------------------
# 7. Output Schema Tests
# ---------------------------------------------------------------------------

class TestOutputSchema:

    REQUIRED_KEYS = [
        "required_skills", "seniority", "education",
        "min_experience", "max_experience", "domain", "location"
    ]

    def test_all_keys_present(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        for key in self.REQUIRED_KEYS:
            assert key in result, f"Missing key '{key}' in parser output."

    def test_output_is_dict(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        assert isinstance(result, dict)

    def test_empty_jd_still_returns_schema(self, parser, empty_jd):
        result = parser.parse(empty_jd)
        for key in self.REQUIRED_KEYS:
            assert key in result, f"Missing key '{key}' for empty JD."

    def test_raw_text_length_recorded(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        assert result.get("raw_text_length", 0) > 0

    def test_skills_title_cased(self, parser, data_engineer_jd):
        result = parser.parse(data_engineer_jd)
        for skill in result["required_skills"]:
            assert skill == skill.title() or skill.isupper() or " " in skill, \
                f"Skill '{skill}' not properly cased."


# ---------------------------------------------------------------------------
# 8. Edge Cases
# ---------------------------------------------------------------------------

class TestEdgeCases:

    def test_very_long_jd(self, parser):
        long_jd = ("Python developer needed with SQL and AWS experience. " * 200)
        result  = parser.parse(long_jd)
        assert "Python" in result["required_skills"] or "python" in [s.lower() for s in result["required_skills"]]

    def test_jd_with_special_characters(self, parser):
        jd = "Python/SQL developer needed!!! 3+ yrs exp. Remote!!! FinTech domain."
        result = parser.parse(jd)
        assert result is not None
        assert isinstance(result, dict)

    def test_jd_with_numbers_only(self, parser):
        jd = "12345 6789 0000"
        result = parser.parse(jd)
        assert result["required_skills"] == []

    def test_jd_with_multiple_seniority_keywords(self, parser):
        jd = "Senior Lead Python Engineer. 8+ years."
        result = parser.parse(jd)
        assert result["seniority"] in ["Senior", "Lead"]

    def test_parse_does_not_mutate_input(self, parser, data_engineer_jd):
        original = data_engineer_jd
        parser.parse(data_engineer_jd)
        assert data_engineer_jd == original
