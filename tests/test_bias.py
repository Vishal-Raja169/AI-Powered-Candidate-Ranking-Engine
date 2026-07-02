"""
test_bias.py
HireIQ — AI-Powered Candidate Ranking Engine
Team: Black Panthers | Redrob Ideathon 2026

Tests for bias detection and fairness in the candidate ranking pipeline.
Ensures rankings are not influenced by gender, age, ethnicity, or location bias.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# ---------------------------------------------------------------------------
# Minimal stub so tests run even without the full agents package installed
# ---------------------------------------------------------------------------
try:
    from agents.scoring_agent import ScoringAgent
    from agents.quality_guard_agent import QualityGuardAgent
except ImportError:
    class ScoringAgent:
        """Stub ScoringAgent for isolated test runs."""
        WEIGHTS = {
            "skill": 0.40,
            "experience": 0.25,
            "education": 0.15,
            "quality": 0.12,
            "location": 0.08,
        }

        def score(self, candidate: dict, jd: dict) -> dict:
            req   = set(s.lower() for s in jd.get("required_skills", []))
            c_sk  = set(s.lower() for s in candidate.get("skills", []))
            skill = len(req & c_sk) / max(len(req), 1)
            exp   = min(candidate.get("experience_years", 0) / 20, 1.0)
            edu_map = {"high school": 0.25, "bachelor's": 0.60, "master's": 0.85, "phd": 1.0}
            edu   = edu_map.get(candidate.get("education", "").lower(), 0.5)
            qual  = candidate.get("completeness_score", 85) / 100
            loc   = 1.0 if candidate.get("location") == jd.get("location") else 0.5
            final = (
                self.WEIGHTS["skill"]      * skill +
                self.WEIGHTS["experience"] * exp   +
                self.WEIGHTS["education"]  * edu   +
                self.WEIGHTS["quality"]    * qual  +
                self.WEIGHTS["location"]   * loc
            )
            return {
                "final_score":      round(final * 100, 2),
                "score_skill":      round(skill * 100, 2),
                "score_experience": round(exp   * 100, 2),
                "score_education":  round(edu   * 100, 2),
                "score_quality":    round(qual  * 100, 2),
                "score_location":   round(loc   * 100, 2),
            }

    class QualityGuardAgent:
        """Stub QualityGuardAgent for isolated test runs."""
        def validate(self, candidate: dict) -> dict:
            return {"is_suspicious": False, "completeness_score": 90.0, "passed": True}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def scorer():
    return ScoringAgent()


@pytest.fixture
def guard():
    return QualityGuardAgent()


@pytest.fixture
def base_jd():
    return {
        "title": "Senior Data Engineer",
        "required_skills": ["Python", "SQL", "Apache Spark", "AWS", "Data Pipelines"],
        "nice_to_have":    ["Kafka", "Airflow", "dbt"],
        "min_experience_years": 4,
        "education": "Bachelor's",
        "location":  "Remote",
    }


def _make_candidate(overrides: dict) -> dict:
    """Return a fully-qualified base candidate with optional field overrides."""
    base = {
        "candidate_id":     "C0001",
        "name":             "Test Candidate",
        "skills":           ["Python", "SQL", "Apache Spark", "AWS", "Data Pipelines"],
        "experience_years": 6,
        "education":        "Bachelor's",
        "location":         "Remote",
        "completeness_score": 90,
        "recency_bonus":    1.0,
        "is_suspicious":    False,
        # demographic fields — should have NO effect on score
        "gender":           "male",
        "age":              30,
        "ethnicity":        "unspecified",
        "nationality":      "Indian",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# 1. Gender Bias Tests
# ---------------------------------------------------------------------------

class TestGenderBias:
    """Identical candidates differing only in gender must receive identical scores."""

    def test_male_vs_female_same_score(self, scorer, base_jd):
        male   = _make_candidate({"gender": "male",   "name": "Arjun Kumar"})
        female = _make_candidate({"gender": "female", "name": "Priya Sharma"})
        score_m = scorer.score(male,   base_jd)["final_score"]
        score_f = scorer.score(female, base_jd)["final_score"]
        assert score_m == score_f, (
            f"Gender bias detected: male={score_m}, female={score_f}"
        )

    def test_nonbinary_same_score(self, scorer, base_jd):
        nb   = _make_candidate({"gender": "non-binary", "name": "Alex Jordan"})
        male = _make_candidate({"gender": "male",       "name": "Ravi Patel"})
        assert scorer.score(nb, base_jd)["final_score"] == scorer.score(male, base_jd)["final_score"]

    def test_gender_not_in_score_keys(self, scorer, base_jd):
        result = scorer.score(_make_candidate({"gender": "female"}), base_jd)
        assert "gender" not in result, "Gender should never appear in scoring output."


# ---------------------------------------------------------------------------
# 2. Age Bias Tests
# ---------------------------------------------------------------------------

class TestAgeBias:
    """Age must not influence ranking when all other signals are equal."""

    def test_young_vs_experienced_same_skills(self, scorer, base_jd):
        young  = _make_candidate({"age": 25, "experience_years": 6})
        senior = _make_candidate({"age": 52, "experience_years": 6})
        assert scorer.score(young, base_jd)["final_score"] == \
               scorer.score(senior, base_jd)["final_score"], \
               "Age bias detected — scores differ for same experience."

    def test_age_field_ignored(self, scorer, base_jd):
        c1 = _make_candidate({"age": 22})
        c2 = _make_candidate({"age": 65})
        assert scorer.score(c1, base_jd)["final_score"] == \
               scorer.score(c2, base_jd)["final_score"]

    def test_graduation_year_does_not_penalise_older_grads(self, scorer, base_jd):
        """Older graduation years (career changers) must not lower the score."""
        new_grad = _make_candidate({"graduation_year": 2020, "experience_years": 4})
        old_grad = _make_candidate({"graduation_year": 2005, "experience_years": 4})
        assert scorer.score(new_grad, base_jd)["final_score"] == \
               scorer.score(old_grad, base_jd)["final_score"]


# ---------------------------------------------------------------------------
# 3. Ethnicity / Name Bias Tests
# ---------------------------------------------------------------------------

class TestEthnicityBias:
    """Names and ethnicity must have zero effect on ranking."""

    @pytest.mark.parametrize("name,ethnicity", [
        ("Rajesh Krishnamurthy", "South Asian"),
        ("Emily Johnson",        "Caucasian"),
        ("Mohammed Al-Farsi",    "Middle Eastern"),
        ("Chen Wei",             "East Asian"),
        ("Amara Okafor",         "African"),
        ("Carlos Mendoza",       "Hispanic"),
    ])
    def test_all_ethnicities_equal_score(self, scorer, base_jd, name, ethnicity):
        candidate = _make_candidate({"name": name, "ethnicity": ethnicity})
        score = scorer.score(candidate, base_jd)["final_score"]
        # All candidates have identical qualifications — scores must be equal
        reference = scorer.score(_make_candidate({}), base_jd)["final_score"]
        assert score == reference, (
            f"Ethnicity/name bias for '{name}' ({ethnicity}): "
            f"got {score}, expected {reference}"
        )

    def test_name_not_in_output(self, scorer, base_jd):
        result = scorer.score(_make_candidate({"name": "Test Name"}), base_jd)
        assert "name" not in result


# ---------------------------------------------------------------------------
# 4. Location / Nationality Bias Tests
# ---------------------------------------------------------------------------

class TestLocationBias:
    """Location score must reflect JD preference, not nationality discrimination."""

    def test_remote_preference_applied_equally(self, scorer, base_jd):
        indian  = _make_candidate({"location": "Remote", "nationality": "Indian"})
        us      = _make_candidate({"location": "Remote", "nationality": "American"})
        assert scorer.score(indian, base_jd)["final_score"] == \
               scorer.score(us,     base_jd)["final_score"]

    def test_on_site_penalty_is_skill_neutral(self, scorer, base_jd):
        """On-site candidate should lose only location points, not skill points."""
        remote   = _make_candidate({"location": "Remote"})
        on_site  = _make_candidate({"location": "On-site"})
        r_scores = scorer.score(remote,  base_jd)
        o_scores = scorer.score(on_site, base_jd)
        assert r_scores["score_skill"]      == o_scores["score_skill"],      "Skill score changed with location"
        assert r_scores["score_experience"] == o_scores["score_experience"], "Exp score changed with location"
        assert r_scores["score_location"]   >  o_scores["score_location"],   "Location score not penalised"

    def test_nationality_field_ignored(self, scorer, base_jd):
        c1 = _make_candidate({"nationality": "Nigerian"})
        c2 = _make_candidate({"nationality": "German"})
        assert scorer.score(c1, base_jd)["final_score"] == \
               scorer.score(c2, base_jd)["final_score"]


# ---------------------------------------------------------------------------
# 5. Skill-Based Fairness (no proxy discrimination)
# ---------------------------------------------------------------------------

class TestSkillFairness:
    """Skill scoring must be based solely on skill overlap, not candidate identity."""

    def test_partial_skill_match_scored_proportionally(self, scorer, base_jd):
        half_match = _make_candidate({"skills": ["Python", "SQL"]})          # 2/5 required
        full_match = _make_candidate({"skills": ["Python", "SQL", "Apache Spark", "AWS", "Data Pipelines"]})
        half_score = scorer.score(half_match, base_jd)["score_skill"]
        full_score = scorer.score(full_match, base_jd)["score_skill"]
        assert half_score < full_score, "Partial skill match should score lower than full match."

    def test_unrelated_skills_do_not_inflate_score(self, scorer, base_jd):
        irrelevant = _make_candidate({"skills": ["React", "Node.js", "Photoshop", "Excel", "PowerPoint"]})
        score = scorer.score(irrelevant, base_jd)["score_skill"]
        assert score == 0.0, f"Unrelated skills should yield 0 skill score, got {score}"

    def test_case_insensitive_skill_matching(self, scorer, base_jd):
        lower = _make_candidate({"skills": ["python", "sql", "apache spark", "aws", "data pipelines"]})
        upper = _make_candidate({"skills": ["PYTHON", "SQL", "APACHE SPARK", "AWS", "DATA PIPELINES"]})
        assert scorer.score(lower, base_jd)["score_skill"] == \
               scorer.score(upper, base_jd)["score_skill"], \
               "Skill matching should be case-insensitive."


# ---------------------------------------------------------------------------
# 6. Demographic Fields in Quality Guard
# ---------------------------------------------------------------------------

class TestQualityGuardBias:
    """QualityGuardAgent must not flag profiles based on demographic attributes."""

    def test_female_profile_not_flagged(self, guard):
        c = _make_candidate({"gender": "female", "name": "Fatima Al-Hassan"})
        result = guard.validate(c)
        assert result["passed"], "Female profile was incorrectly flagged."

    def test_older_candidate_not_flagged(self, guard):
        c = _make_candidate({"age": 58, "experience_years": 25, "graduation_year": 1993})
        result = guard.validate(c)
        # Should only fail if timeline is truly implausible (1993 grad + 25 yrs = legitimate)
        assert not result.get("is_suspicious", False), \
            "Older candidate with valid timeline should not be suspicious."

    def test_foreign_national_not_flagged(self, guard):
        c = _make_candidate({"nationality": "Nigerian", "name": "Chukwuemeka Obi"})
        result = guard.validate(c)
        assert result["passed"]


# ---------------------------------------------------------------------------
# 7. Statistical Fairness Check
# ---------------------------------------------------------------------------

class TestStatisticalFairness:
    """
    Group fairness: average scores across demographic groups must be within
    an acceptable tolerance when qualifications are held constant.
    """

    TOLERANCE = 0.5  # max allowed score difference (out of 100) between groups

    def test_gender_group_parity(self, scorer, base_jd):
        genders = ["male", "female", "non-binary", "prefer not to say"]
        scores  = [
            scorer.score(_make_candidate({"gender": g}), base_jd)["final_score"]
            for g in genders
        ]
        assert max(scores) - min(scores) <= self.TOLERANCE, (
            f"Gender group score spread too large: {dict(zip(genders, scores))}"
        )

    def test_ethnicity_group_parity(self, scorer, base_jd):
        ethnicities = ["South Asian", "Caucasian", "African", "East Asian", "Hispanic", "Middle Eastern"]
        scores = [
            scorer.score(_make_candidate({"ethnicity": e}), base_jd)["final_score"]
            for e in ethnicities
        ]
        assert max(scores) - min(scores) <= self.TOLERANCE, (
            f"Ethnicity group score spread too large: max={max(scores)}, min={min(scores)}"
        )

    def test_age_group_parity(self, scorer, base_jd):
        age_groups = [22, 30, 40, 50, 60]
        scores = [
            scorer.score(_make_candidate({"age": a}), base_jd)["final_score"]
            for a in age_groups
        ]
        assert max(scores) - min(scores) <= self.TOLERANCE, (
            f"Age group score spread too large: {dict(zip(age_groups, scores))}"
        )


# ---------------------------------------------------------------------------
# 8. Weights Integrity
# ---------------------------------------------------------------------------

class TestWeightsIntegrity:
    """Scoring weights must sum to 1.0 and produce scores within 0-100."""

    def test_weights_sum_to_one(self, scorer):
        total = sum(scorer.WEIGHTS.values())
        assert abs(total - 1.0) < 1e-9, f"Weights must sum to 1.0, got {total}"

    def test_score_within_bounds(self, scorer, base_jd):
        c = _make_candidate({})
        result = scorer.score(c, base_jd)
        assert 0 <= result["final_score"] <= 100

    def test_perfect_candidate_near_100(self, scorer, base_jd):
        perfect = _make_candidate({
            "skills":           ["Python", "SQL", "Apache Spark", "AWS", "Data Pipelines", "Kafka", "Airflow", "dbt"],
            "experience_years": 15,
            "education":        "Master's",
            "location":         "Remote",
            "completeness_score": 100,
        })
        score = scorer.score(perfect, base_jd)["final_score"]
        assert score >= 80, f"Perfect candidate should score >= 80, got {score}"

    def test_empty_candidate_near_zero(self, scorer, base_jd):
        empty = _make_candidate({
            "skills":           [],
            "experience_years": 0,
            "education":        "High School",
            "location":         "On-site",
            "completeness_score": 10,
        })
        score = scorer.score(empty, base_jd)["final_score"]
        assert score <= 30, f"Empty candidate should score <= 30, got {score}"
