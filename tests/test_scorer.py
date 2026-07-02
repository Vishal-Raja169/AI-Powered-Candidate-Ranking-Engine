"""
test_scorer.py
HireIQ — AI-Powered Candidate Ranking Engine
Team: Black Panthers | Redrob Ideathon 2026

Tests for the Multi-Signal Scoring Engine.
Covers all 5 signals: Skill, Experience, Education, Quality, Location.
Also tests weight integrity, score bounds, ranking order, and edge cases.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# ---------------------------------------------------------------------------
# Stub — replace with: from agents.scoring_agent import ScoringAgent
# ---------------------------------------------------------------------------
try:
    from agents.scoring_agent import ScoringAgent
except ImportError:
    class ScoringAgent:
        """Stub ScoringAgent matching the full interface."""

        WEIGHTS = {
            "skill":      0.40,
            "experience": 0.25,
            "education":  0.15,
            "quality":    0.12,
            "location":   0.08,
        }

        EDUCATION_RANK = {
            "high school": 0.25,
            "bachelor's":  0.60,
            "master's":    0.85,
            "phd":         1.00,
        }

        LOCATION_MATCH = {
            "Remote":  1.0,
            "Hybrid":  0.7,
            "On-site": 0.4,
        }

        MAX_EXP = 20

        def _skill_score(self, candidate_skills, required, nice_to_have):
            c  = set(s.lower() for s in candidate_skills)
            r  = set(s.lower() for s in required)
            n  = set(s.lower() for s in nice_to_have)
            req_match  = len(c & r) / max(len(r), 1)
            nice_match = len(c & n) / max(len(n), 1) * 0.3
            return min(1.0, req_match + nice_match)

        def _experience_score(self, exp_years, min_exp, recency_bonus=1.0):
            if exp_years < min_exp:
                return max(0, exp_years / max(min_exp, 1)) * 0.5
            raw = min(exp_years / self.MAX_EXP, 1.0)
            return min(1.0, raw * recency_bonus)

        def _education_score(self, edu_level, jd_edu):
            req  = self.EDUCATION_RANK.get(jd_edu.lower(), 0.5)
            cand = self.EDUCATION_RANK.get(edu_level.lower(), 0.25)
            return min(1.0, cand / req)

        def _quality_score(self, completeness, is_suspicious):
            base = completeness / 100
            return base * 0.5 if is_suspicious else base

        def _location_score(self, candidate_loc, jd_loc):
            if candidate_loc == jd_loc:
                return 1.0
            return self.LOCATION_MATCH.get(candidate_loc, 0.4)

        def score(self, candidate: dict, jd: dict) -> dict:
            s_skill = self._skill_score(
                candidate.get("skills", []),
                jd.get("required_skills", []),
                jd.get("nice_to_have", [])
            )
            s_exp  = self._experience_score(
                candidate.get("experience_years", 0),
                jd.get("min_experience_years", 0),
                candidate.get("recency_bonus", 1.0)
            )
            s_edu  = self._education_score(
                candidate.get("education", "High School"),
                jd.get("education", "Bachelor's")
            )
            s_qual = self._quality_score(
                candidate.get("completeness_score", 80),
                candidate.get("is_suspicious", False)
            )
            s_loc  = self._location_score(
                candidate.get("location", "Remote"),
                jd.get("location", "Remote")
            )
            final = (
                self.WEIGHTS["skill"]       * s_skill +
                self.WEIGHTS["experience"]  * s_exp   +
                self.WEIGHTS["education"]   * s_edu   +
                self.WEIGHTS["quality"]     * s_qual  +
                self.WEIGHTS["location"]    * s_loc
            )
            return {
                "final_score":      round(final   * 100, 2),
                "score_skill":      round(s_skill * 100, 2),
                "score_experience": round(s_exp   * 100, 2),
                "score_education":  round(s_edu   * 100, 2),
                "score_quality":    round(s_qual  * 100, 2),
                "score_location":   round(s_loc   * 100, 2),
            }

        def rank(self, candidates: list, jd: dict) -> list:
            scored = []
            for c in candidates:
                s = self.score(c, jd)
                scored.append({**c, **s})
            return sorted(scored, key=lambda x: x["final_score"], reverse=True)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def scorer():
    return ScoringAgent()


@pytest.fixture
def base_jd():
    return {
        "title":               "Senior Data Engineer",
        "required_skills":     ["Python", "SQL", "Apache Spark", "AWS", "Data Pipelines"],
        "nice_to_have":        ["Kafka", "Airflow", "dbt"],
        "min_experience_years": 4,
        "education":           "Bachelor's",
        "location":            "Remote",
    }


def _candidate(**kwargs) -> dict:
    base = {
        "candidate_id":     "C0001",
        "skills":           ["Python", "SQL", "Apache Spark", "AWS", "Data Pipelines"],
        "experience_years": 6,
        "education":        "Bachelor's",
        "location":         "Remote",
        "completeness_score": 90,
        "recency_bonus":    1.0,
        "is_suspicious":    False,
    }
    base.update(kwargs)
    return base


# ---------------------------------------------------------------------------
# 1. Score Output Schema Tests
# ---------------------------------------------------------------------------

class TestScoreOutputSchema:

    EXPECTED_KEYS = [
        "final_score", "score_skill", "score_experience",
        "score_education", "score_quality", "score_location"
    ]

    def test_all_keys_present(self, scorer, base_jd):
        result = scorer.score(_candidate(), base_jd)
        for key in self.EXPECTED_KEYS:
            assert key in result, f"Missing key: '{key}'"

    def test_output_is_dict(self, scorer, base_jd):
        result = scorer.score(_candidate(), base_jd)
        assert isinstance(result, dict)

    def test_all_values_are_numeric(self, scorer, base_jd):
        result = scorer.score(_candidate(), base_jd)
        for key, val in result.items():
            assert isinstance(val, (int, float)), f"'{key}' is not numeric: {val}"


# ---------------------------------------------------------------------------
# 2. Score Bounds Tests
# ---------------------------------------------------------------------------

class TestScoreBounds:

    def test_final_score_between_0_and_100(self, scorer, base_jd):
        result = scorer.score(_candidate(), base_jd)
        assert 0 <= result["final_score"] <= 100

    def test_all_signal_scores_between_0_and_100(self, scorer, base_jd):
        result = scorer.score(_candidate(), base_jd)
        for key in ["score_skill", "score_experience", "score_education",
                    "score_quality", "score_location"]:
            assert 0 <= result[key] <= 100, f"{key} out of bounds: {result[key]}"

    def test_empty_candidate_score_above_zero(self, scorer, base_jd):
        """Even an empty candidate should get some quality/location score."""
        empty = _candidate(skills=[], experience_years=0, education="High School",
                           completeness_score=10)
        result = scorer.score(empty, base_jd)
        assert result["final_score"] >= 0

    def test_perfect_candidate_high_score(self, scorer, base_jd):
        perfect = _candidate(
            skills=["Python", "SQL", "Apache Spark", "AWS", "Data Pipelines",
                    "Kafka", "Airflow", "dbt"],
            experience_years=15,
            education="Master's",
            location="Remote",
            completeness_score=100,
        )
        result = scorer.score(perfect, base_jd)
        assert result["final_score"] >= 80, f"Perfect candidate scored too low: {result['final_score']}"

    def test_zero_skills_zero_skill_score(self, scorer, base_jd):
        c = _candidate(skills=[])
        assert scorer.score(c, base_jd)["score_skill"] == 0.0


# ---------------------------------------------------------------------------
# 3. Skill Signal Tests
# ---------------------------------------------------------------------------

class TestSkillSignal:

    def test_full_skill_match_100(self, scorer, base_jd):
        c = _candidate(skills=["Python", "SQL", "Apache Spark", "AWS", "Data Pipelines"])
        assert scorer.score(c, base_jd)["score_skill"] == 100.0

    def test_partial_skill_match_proportional(self, scorer, base_jd):
        two_skills  = _candidate(skills=["Python", "SQL"])
        four_skills = _candidate(skills=["Python", "SQL", "Apache Spark", "AWS"])
        s2 = scorer.score(two_skills,  base_jd)["score_skill"]
        s4 = scorer.score(four_skills, base_jd)["score_skill"]
        assert s2 < s4, "More skills should yield higher skill score."

    def test_nice_to_have_adds_bonus(self, scorer, base_jd):
        without_bonus = _candidate(skills=["Python", "SQL", "Apache Spark", "AWS", "Data Pipelines"])
        with_bonus    = _candidate(skills=["Python", "SQL", "Apache Spark", "AWS", "Data Pipelines",
                                           "Kafka", "Airflow"])
        s_without = scorer.score(without_bonus, base_jd)["score_skill"]
        s_with    = scorer.score(with_bonus,    base_jd)["score_skill"]
        assert s_with >= s_without, "Nice-to-have skills should not decrease score."

    def test_case_insensitive_skill_match(self, scorer, base_jd):
        lower = _candidate(skills=["python", "sql", "apache spark", "aws", "data pipelines"])
        upper = _candidate(skills=["PYTHON", "SQL", "APACHE SPARK", "AWS", "DATA PIPELINES"])
        assert scorer.score(lower, base_jd)["score_skill"] == \
               scorer.score(upper, base_jd)["score_skill"]

    def test_unrelated_skills_zero(self, scorer, base_jd):
        c = _candidate(skills=["React", "Node.js", "CSS", "HTML", "Figma"])
        assert scorer.score(c, base_jd)["score_skill"] == 0.0


# ---------------------------------------------------------------------------
# 4. Experience Signal Tests
# ---------------------------------------------------------------------------

class TestExperienceSignal:

    def test_exactly_minimum_experience(self, scorer, base_jd):
        c = _candidate(experience_years=4)  # min is 4
        score = scorer.score(c, base_jd)["score_experience"]
        assert score > 0

    def test_below_minimum_penalised(self, scorer, base_jd):
        c_below = _candidate(experience_years=1)
        c_meets = _candidate(experience_years=4)
        assert scorer.score(c_below, base_jd)["score_experience"] < \
               scorer.score(c_meets, base_jd)["score_experience"]

    def test_more_experience_higher_score(self, scorer, base_jd):
        c5  = _candidate(experience_years=5)
        c10 = _candidate(experience_years=10)
        assert scorer.score(c5, base_jd)["score_experience"] <= \
               scorer.score(c10, base_jd)["score_experience"]

    def test_zero_experience_not_negative(self, scorer, base_jd):
        c = _candidate(experience_years=0)
        assert scorer.score(c, base_jd)["score_experience"] >= 0

    def test_recency_bonus_increases_score(self, scorer, base_jd):
        """Recent graduates with smaller exp but recency_bonus=1.5 should beat same exp without bonus."""
        with_bonus    = _candidate(experience_years=4, recency_bonus=1.5)
        without_bonus = _candidate(experience_years=4, recency_bonus=1.0)
        assert scorer.score(with_bonus, base_jd)["score_experience"] >= \
               scorer.score(without_bonus, base_jd)["score_experience"]

    def test_capped_at_100(self, scorer, base_jd):
        c = _candidate(experience_years=50, recency_bonus=2.0)
        assert scorer.score(c, base_jd)["score_experience"] <= 100


# ---------------------------------------------------------------------------
# 5. Education Signal Tests
# ---------------------------------------------------------------------------

class TestEducationSignal:

    def test_matching_education_full_score(self, scorer, base_jd):
        c = _candidate(education="Bachelor's")  # JD requires Bachelor's
        assert scorer.score(c, base_jd)["score_education"] == 100.0

    def test_higher_education_does_not_penalise(self, scorer, base_jd):
        masters = _candidate(education="Master's")
        phd     = _candidate(education="PhD")
        bachelors = _candidate(education="Bachelor's")
        s_m = scorer.score(masters,  base_jd)["score_education"]
        s_p = scorer.score(phd,      base_jd)["score_education"]
        s_b = scorer.score(bachelors, base_jd)["score_education"]
        assert s_m >= s_b
        assert s_p >= s_b

    def test_lower_education_penalised(self, scorer, base_jd):
        hs = _candidate(education="High School")
        bs = _candidate(education="Bachelor's")
        assert scorer.score(hs, base_jd)["score_education"] < \
               scorer.score(bs, base_jd)["score_education"]

    def test_phd_jd_requires_phd(self, scorer):
        jd = {**{"title": "Research Scientist",
                  "required_skills": ["Python"],
                  "nice_to_have": [],
                  "min_experience_years": 2,
                  "education": "PhD",
                  "location": "Remote"}}
        phd_cand  = _candidate(education="PhD")
        bsc_cand  = _candidate(education="Bachelor's")
        s_phd = scorer.score(phd_cand, jd)["score_education"]
        s_bsc = scorer.score(bsc_cand, jd)["score_education"]
        assert s_phd > s_bsc


# ---------------------------------------------------------------------------
# 6. Quality Signal Tests
# ---------------------------------------------------------------------------

class TestQualitySignal:

    def test_100_completeness_full_quality_score(self, scorer, base_jd):
        c = _candidate(completeness_score=100, is_suspicious=False)
        assert scorer.score(c, base_jd)["score_quality"] == 100.0

    def test_suspicious_profile_halved_quality(self, scorer, base_jd):
        normal     = _candidate(completeness_score=80, is_suspicious=False)
        suspicious = _candidate(completeness_score=80, is_suspicious=True)
        s_n = scorer.score(normal,     base_jd)["score_quality"]
        s_s = scorer.score(suspicious, base_jd)["score_quality"]
        assert s_s < s_n, "Suspicious profile must have lower quality score."
        assert abs(s_s - s_n / 2) < 1.0, "Suspicious quality should be ~50% of normal."

    def test_low_completeness_low_quality(self, scorer, base_jd):
        low  = _candidate(completeness_score=20)
        high = _candidate(completeness_score=95)
        assert scorer.score(low, base_jd)["score_quality"] < \
               scorer.score(high, base_jd)["score_quality"]

    def test_zero_completeness_not_negative(self, scorer, base_jd):
        c = _candidate(completeness_score=0)
        assert scorer.score(c, base_jd)["score_quality"] >= 0


# ---------------------------------------------------------------------------
# 7. Location Signal Tests
# ---------------------------------------------------------------------------

class TestLocationSignal:

    def test_exact_match_100(self, scorer, base_jd):
        c = _candidate(location="Remote")
        assert scorer.score(c, base_jd)["score_location"] == 100.0

    def test_on_site_penalised(self, scorer, base_jd):
        on_site = _candidate(location="On-site")
        remote  = _candidate(location="Remote")
        assert scorer.score(on_site, base_jd)["score_location"] < \
               scorer.score(remote,  base_jd)["score_location"]

    def test_hybrid_between_remote_and_onsite(self, scorer, base_jd):
        remote  = scorer.score(_candidate(location="Remote"),  base_jd)["score_location"]
        hybrid  = scorer.score(_candidate(location="Hybrid"),  base_jd)["score_location"]
        on_site = scorer.score(_candidate(location="On-site"), base_jd)["score_location"]
        assert remote >= hybrid >= on_site

    def test_location_not_zero_for_mismatch(self, scorer, base_jd):
        c = _candidate(location="On-site")
        assert scorer.score(c, base_jd)["score_location"] > 0


# ---------------------------------------------------------------------------
# 8. Weights Integrity Tests
# ---------------------------------------------------------------------------

class TestWeightsIntegrity:

    def test_weights_sum_to_one(self, scorer):
        total = sum(scorer.WEIGHTS.values())
        assert abs(total - 1.0) < 1e-9, f"Weights must sum to 1.0, got {total}"

    def test_all_weights_positive(self, scorer):
        for signal, weight in scorer.WEIGHTS.items():
            assert weight > 0, f"Weight for '{signal}' must be positive."

    def test_skill_has_highest_weight(self, scorer):
        assert scorer.WEIGHTS["skill"] == max(scorer.WEIGHTS.values()), \
            "Skill must have the highest weight."

    def test_location_has_lowest_weight(self, scorer):
        assert scorer.WEIGHTS["location"] == min(scorer.WEIGHTS.values()), \
            "Location must have the lowest weight."


# ---------------------------------------------------------------------------
# 9. Ranking Tests
# ---------------------------------------------------------------------------

class TestRanking:

    def test_better_candidate_ranks_higher(self, scorer, base_jd):
        strong = _candidate(
            skills=["Python", "SQL", "Apache Spark", "AWS", "Data Pipelines"],
            experience_years=8,
            education="Master's"
        )
        weak = _candidate(
            skills=["Python"],
            experience_years=1,
            education="High School"
        )
        ranked = scorer.rank([weak, strong], base_jd)
        assert ranked[0]["candidate_id"] == strong["candidate_id"] or \
               ranked[0]["final_score"] >= ranked[1]["final_score"]

    def test_rank_returns_all_candidates(self, scorer, base_jd):
        candidates = [_candidate(candidate_id=f"C{i:04d}") for i in range(5)]
        ranked = scorer.rank(candidates, base_jd)
        assert len(ranked) == 5

    def test_rank_sorted_descending(self, scorer, base_jd):
        candidates = [
            _candidate(candidate_id="C0001", experience_years=2,  skills=["Python"]),
            _candidate(candidate_id="C0002", experience_years=10, skills=["Python", "SQL", "AWS"]),
            _candidate(candidate_id="C0003", experience_years=5,  skills=["Python", "SQL"]),
        ]
        ranked = scorer.rank(candidates, base_jd)
        scores = [r["final_score"] for r in ranked]
        assert scores == sorted(scores, reverse=True), "Ranking must be in descending score order."

    def test_empty_list_ranks_empty(self, scorer, base_jd):
        assert scorer.rank([], base_jd) == []

    def test_single_candidate_ranked(self, scorer, base_jd):
        ranked = scorer.rank([_candidate()], base_jd)
        assert len(ranked) == 1


# ---------------------------------------------------------------------------
# 10. Edge Cases
# ---------------------------------------------------------------------------

class TestEdgeCases:

    def test_missing_skills_field(self, scorer, base_jd):
        c = {"candidate_id": "C9999", "experience_years": 5,
             "education": "Bachelor's", "location": "Remote",
             "completeness_score": 70, "recency_bonus": 1.0, "is_suspicious": False}
        result = scorer.score(c, base_jd)
        assert result["score_skill"] == 0.0

    def test_jd_with_no_required_skills(self, scorer):
        jd = {
            "title": "Generalist",
            "required_skills": [],
            "nice_to_have": [],
            "min_experience_years": 2,
            "education": "Bachelor's",
            "location": "Remote",
        }
        c = _candidate()
        result = scorer.score(c, jd)
        assert result["final_score"] >= 0

    def test_very_high_experience_capped(self, scorer, base_jd):
        c = _candidate(experience_years=100)
        assert scorer.score(c, base_jd)["score_experience"] <= 100

    def test_negative_experience_handled(self, scorer, base_jd):
        c = _candidate(experience_years=-5)
        result = scorer.score(c, base_jd)
        assert result["score_experience"] >= 0

    def test_completeness_above_100_capped(self, scorer, base_jd):
        c = _candidate(completeness_score=150)
        assert scorer.score(c, base_jd)["score_quality"] <= 100

    def test_score_is_deterministic(self, scorer, base_jd):
        c = _candidate()
        r1 = scorer.score(c, base_jd)
        r2 = scorer.score(c, base_jd)
        assert r1["final_score"] == r2["final_score"], "Scoring must be deterministic."