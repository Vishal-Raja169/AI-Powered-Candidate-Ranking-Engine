# HireIQ — AI-Powered Candidate Ranking Engine

> **Team:** Black Panthers | **Leader:** Vishal Raja | **Track:** AI Systems Architect  
> **Event:** Redrob Ideathon 2026

---

## Overview

HireIQ is an end-to-end AI pipeline that ingests a Job Description (JD) and a pool of candidate profiles, then returns a **ranked list with explainable scores**.

### Key Features
- **Multi-Signal Scoring** — Combines NLP skill matching, seniority alignment, experience depth & recency bias
- **Explainable AI** — Every ranking surfaces Top-3 reasons; no black-box outputs
- **Data Quality Guard** — Flags suspicious, incomplete, or inconsistent profiles before ranking
- **Fast & Lightweight** — <2s latency on 10K candidates, CPU-only (no GPU required)

### Scoring Weights
| Signal | Weight |
|--------|--------|
| Skills Match | 40% |
| Experience | 25% |
| Education | 15% |
| Profile Quality | 12% |
| Location Fit | 8% |

---

## Tech Stack

| Layer | Technologies |
|-------|-------------|
| NLP & Embeddings | spaCy `en_core_web_trf`, Sentence-BERT `all-MiniLM-L6-v2`, HuggingFace |
| Vector Search | FAISS `IndexFlatIP` |
| Backend API | FastAPI, Celery, Redis |
| Database | PostgreSQL |
| Data Processing | NumPy, Pandas, Scikit-learn |
| Frontend | React.js, Recharts |
| DevOps | Docker, GitHub Actions, AWS EC2 |

---

## Project Structure

```
hireiq/
├── src/
│   ├── jd_parser/          # NLP pipeline for JD extraction
│   ├── embedding/          # Sentence-BERT embeddings + FAISS index
│   ├── scoring/            # Multi-signal scoring engine
│   ├── validation/         # Data quality guard
│   ├── api/                # FastAPI REST endpoints
│   └── utils/              # Shared utilities
├── tests/                  # Unit & integration tests
├── notebooks/              # EDA + evaluation notebooks
├── data/                   # Raw and processed datasets
├── docker/                 # Docker configs
├── scripts/                # Setup and utility scripts
└── .github/workflows/      # CI/CD pipeline
```

---

## Quick Start

### 1. Clone & Setup

```bash
git clone https://github.com/blackpanthers/hireiq.git
cd hireiq
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_trf
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your DB credentials and Redis URL
```

### 3. Run with Docker

```bash
docker-compose up --build
```

### 4. API is live at
```
http://localhost:8000/docs
```

---

## API Usage

### Rank Candidates for a JD

```bash
curl -X POST "http://localhost:8000/api/v1/rank" \
  -H "Content-Type: application/json" \
  -d '{
    "jd_text": "We are looking for a Senior Python Developer...",
    "top_n": 10,
    "location": "Chennai"
  }'
```

### Response
```json
{
  "ranked_candidates": [
    {
      "candidate_id": "C001",
      "name": "John Doe",
      "final_score": 87.4,
      "signal_breakdown": {
        "skills": 91.0,
        "experience": 84.0,
        "education": 80.0,
        "quality": 90.0,
        "location": 100.0
      },
      "explanation": {
        "top_reasons": [
          "Strong match on 8/10 required skills (Python, FastAPI, PostgreSQL...)",
          "6 years of relevant backend experience (recency weighted)",
          "M.Tech in Computer Science aligns with JD education requirement"
        ],
        "skill_gaps": ["Kubernetes", "GraphQL"],
        "contrastive": "Ranked #1 because 15% stronger skill match than next candidate"
      },
      "quality_flags": []
    }
  ],
  "total_candidates_evaluated": 1500,
  "processing_time_seconds": 1.8
}
```

---

## Performance Metrics

| Metric | Value |
|--------|-------|
| Precision@10 | **92%** |
| NDCG Score | **0.87** |
| End-to-end Latency (10K candidates) | **< 2s** |
| Data Quality Detection Rate | **78%** |
| Memory (FAISS index, 500K profiles) | Fits in 8GB RAM |

---

## Running Tests

```bash
pytest tests/ -v --cov=src
```

---

## License

MIT License — Team Black Panthers, Redrob Ideathon 2026