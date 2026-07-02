# HireIQ — Complete Run Manual
**Team:** Black Panthers | **Event:** Redrob Ideathon 2026 | **Track:** Track 1 — AI Systems Architect

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Folder Structure Explained](#2-folder-structure-explained)
3. [Prerequisites](#3-prerequisites)
4. [Environment Setup](#4-environment-setup)
5. [Running Locally (Without Docker)](#5-running-locally-without-docker)
6. [Running With Docker](#6-running-with-docker)
7. [API Endpoints Reference](#7-api-endpoints-reference)
8. [Agent Manual](#8-agent-manual)
9. [Running the Tests](#9-running-the-tests)
10. [Running the Evaluation Notebook](#10-running-the-evaluation-notebook)
11. [Common Errors & Fixes](#11-common-errors--fixes)

---

## 1. Project Overview

HireIQ is a multi-agent AI pipeline that:
1. **Parses** a Job Description (JD) using NLP to extract skills, seniority, experience range
2. **Scores** candidates using a 5-signal weighted formula
3. **Detects bias** across gender, age, ethnicity, and location
4. **Sends outreach** emails (shortlist / rejection / interview) with personalization
5. **Exposes** everything via a FastAPI REST API

```
JD (JSON) → Agent 1 (Parser) → Agent 2 (Scorer) → Agent 3 (Outreach) → Agent 4 (Bias Check)
                                        ↑
                              Orchestrator coordinates all agents
```

---

## 2. Folder Structure Explained

```
.
├── BlackPanthers_HireIQ_Track.pptx   # Presentation deck
├── Dockerfile                         # Docker image definition
├── Readme.md                          # Project readme
│
├── agents/                            # Core AI agents
│   ├── agent1_parser.py               # JD NLP parser (spaCy NER)
│   ├── agent2_scorer.py               # Multi-signal scoring engine
│   ├── agent3_outreach.py             # Email outreach generator
│   ├── agent4_bias.py                 # Bias detection & fairness checker
│   └── orchestrator.py                # Coordinates all 4 agents end-to-end
│
├── api/                               # FastAPI REST layer
│   ├── main.py                        # App entry point, middleware, startup
│   ├── schemas.py                     # Pydantic request/response models
│   └── routes/
│       ├── candidates.py              # GET/POST candidate endpoints
│       ├── jobs.py                    # GET/POST job description endpoints
│       └── pipeline.py                # POST /rank — full pipeline trigger
│
├── config/
│   └── settings.py                    # All env vars and config (reads .env)
│
├── data/
│   └── sample_jd.json                 # 6 sample job descriptions for testing
│
├── docker-compose.yml                 # Full stack: API + Redis + PostgreSQL + Celery
│
├── docs/
│   └── architecture.md               # System architecture documentation
│
├── requirements.txt                   # Python dependencies
│
├── scripts/
│   ├── embed_resumes.py               # SBERT + FAISS embedding pipeline
│   └── evaluate.ipynb                 # EDA + NDCG + Precision@K evaluation
│
└── tests/
    ├── test_bias.py                   # Bias & fairness tests
    ├── test_outreach.py               # Email outreach tests
    ├── test_parser.py                 # JD parser tests
    └── test_scorer.py                 # Scoring engine tests
```

---

## 3. Prerequisites

### Required Software

| Tool | Version | Install |
|------|---------|---------|
| Python | 3.10+ | https://python.org |
| pip | Latest | Included with Python |
| Docker | 24+ | https://docker.com |
| Docker Compose | 2.x | Included with Docker Desktop |
| Git | Any | https://git-scm.com |

### Check your versions
```bash
python --version       # Should be 3.10+
pip --version
docker --version
docker compose version
```

---

## 4. Environment Setup

### Step 1 — Clone the repository
```bash
git clone https://github.com/KingOfWakanda169/AI-Powered-Candidate-Ranking-Engine.git
cd AI-Powered-Candidate-Ranking-Engine
```

### Step 2 — Create the `.env` file
Create a file named `.env` in the project root:

```bash
# ── App ──────────────────────────────────────────
APP_ENV=development
SECRET_KEY=hireiq_dev_secret_change_in_prod
LOG_LEVEL=info

# ── PostgreSQL ────────────────────────────────────
POSTGRES_DB=hireiq
POSTGRES_USER=hireiq_user
POSTGRES_PASSWORD=hireiq_secret
POSTGRES_HOST=localhost
POSTGRES_PORT=5432

# ── Redis ─────────────────────────────────────────
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_PASSWORD=hireiq_redis

# ── Celery ────────────────────────────────────────
CELERY_BROKER_URL=redis://:hireiq_redis@localhost:6379/0
CELERY_RESULT_URL=redis://:hireiq_redis@localhost:6379/1

# ── ML / FAISS ────────────────────────────────────
SBERT_MODEL=all-MiniLM-L6-v2
FAISS_INDEX_PATH=data/index/faiss_index.bin
METADATA_PATH=data/index/candidate_metadata.json
EMBEDDING_DIM=384

# ── Scoring Weights (must sum to 1.0) ─────────────
WEIGHT_SKILL=0.40
WEIGHT_EXPERIENCE=0.25
WEIGHT_EDUCATION=0.15
WEIGHT_QUALITY=0.12
WEIGHT_LOCATION=0.08

# ── CORS ──────────────────────────────────────────
CORS_ORIGINS=http://localhost:3000

# ── Dev Tools ─────────────────────────────────────
PGADMIN_EMAIL=admin@hireiq.com
PGADMIN_PASSWORD=admin123
FLOWER_USER=admin
FLOWER_PASSWORD=admin123
```

---

## 5. Running Locally (Without Docker)

Use this method for development and quick testing.

### Step 1 — Create a virtual environment
```bash
python -m venv venv

# Activate on Mac/Linux:
source venv/bin/activate

# Activate on Windows:
venv\Scripts\activate
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Download spaCy model
```bash
python -m spacy download en_core_web_sm
```

### Step 4 — Create the data/index directory
```bash
mkdir -p data/index
```

### Step 5 — Build the FAISS index
> This step generates embeddings from your candidate data and saves the FAISS index.
```bash
python scripts/embed_resumes.py --demo
# OR with your own candidates file:
python scripts/embed_resumes.py --input data/candidates.json --output data/index/
```

### Step 6 — Start the FastAPI server
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### Step 7 — Verify it's running
Open your browser:
- API: http://localhost:8000
- Swagger Docs: http://localhost:8000/docs
- Health Check: http://localhost:8000/health

### Step 8 — Test the ranking pipeline
```bash
curl -X POST http://localhost:8000/api/pipeline/rank \
  -H "Content-Type: application/json" \
  -d '{
    "jd_id": "JD001",
    "title": "Senior Data Engineer",
    "required_skills": ["Python", "SQL", "Apache Spark", "AWS"],
    "min_experience_years": 4,
    "education": "Bachelor'\''s",
    "location": "Remote",
    "top_k": 10
  }'
```

---

## 6. Running With Docker

Use this method for a full production-like stack with PostgreSQL, Redis, and Celery.

### Step 1 — Build and start all services
```bash
docker compose up --build
```

### Step 2 — Start with dev tools (PgAdmin + Flower)
```bash
docker compose --profile dev up --build
```

### Step 3 — Build FAISS index inside Docker (first time only)
```bash
docker compose --profile bootstrap run embed_bootstrap
```

### Step 4 — Check all services are running
```bash
docker compose ps
```

Expected output:
```
NAME                 STATUS          PORTS
hireiq_api           running         0.0.0.0:8000->8000/tcp
hireiq_postgres      running         0.0.0.0:5432->5432/tcp
hireiq_redis         running         0.0.0.0:6379->6379/tcp
hireiq_worker        running
hireiq_beat          running
```

### Step 5 — View logs
```bash
# All services
docker compose logs -f

# Specific service
docker compose logs -f api
docker compose logs -f worker
docker compose logs -f postgres
```

### Step 6 — Stop everything
```bash
# Stop but keep data
docker compose down

# Stop and delete all data (clean reset)
docker compose down -v
```

### Docker Service URLs

| Service | URL | Credentials |
|---------|-----|-------------|
| FastAPI | http://localhost:8000 | — |
| Swagger Docs | http://localhost:8000/docs | — |
| PgAdmin | http://localhost:5050 | admin@hireiq.com / admin123 |
| Flower | http://localhost:5555 | admin / admin123 |
| React Frontend | http://localhost:3000 | — |

---

## 7. API Endpoints Reference

### Health Check
```
GET /health
```
Returns API status and version.

---

### Pipeline — Full Ranking
```
POST /api/pipeline/rank
```
**Body:**
```json
{
  "jd_id": "JD001",
  "title": "Senior Data Engineer",
  "required_skills": ["Python", "SQL", "Apache Spark", "AWS", "Data Pipelines"],
  "nice_to_have": ["Kafka", "Airflow", "dbt"],
  "min_experience_years": 4,
  "education": "Bachelor's",
  "domain": "FinTech",
  "location": "Remote",
  "top_k": 10
}
```
**Response:** Ranked list of candidates with scores and explanations.

---

### Candidates
```
GET  /api/candidates/              # List all candidates
GET  /api/candidates/{id}          # Get one candidate
POST /api/candidates/              # Add new candidate
POST /api/candidates/bulk          # Add multiple candidates
```

---

### Jobs
```
GET  /api/jobs/                    # List all JDs
GET  /api/jobs/{jd_id}             # Get one JD
POST /api/jobs/                    # Create new JD
POST /api/jobs/parse               # Parse raw JD text with Agent 1
```

---

## 8. Agent Manual

### Agent 1 — JD Parser (`agents/agent1_parser.py`)

**What it does:** Takes raw Job Description text and extracts structured fields using spaCy NER.

**Input:**
```python
jd_text = "Senior Data Engineer with 4+ years Python, SQL, Apache Spark..."
```

**Output:**
```json
{
  "required_skills": ["Python", "SQL", "Apache Spark"],
  "seniority": "Senior",
  "min_experience": 4,
  "max_experience": 8,
  "education": "Bachelor's",
  "domain": "FinTech",
  "location": "Remote"
}
```

**Run directly:**
```bash
python -c "
from agents.agent1_parser import JDParserAgent
agent = JDParserAgent()
result = agent.parse('Senior Python developer with 5 years experience in FinTech. Remote.')
print(result)
"
```

---

### Agent 2 — Scorer (`agents/agent2_scorer.py`)

**What it does:** Scores each candidate against a JD using 5 weighted signals.

**Scoring formula:**
```
Final Score = 0.40×Skill + 0.25×Experience + 0.15×Education + 0.12×Quality + 0.08×Location
```

**Input:** Candidate dict + JD dict
**Output:** `{ final_score, score_skill, score_experience, score_education, score_quality, score_location }`

**Run directly:**
```bash
python -c "
from agents.agent2_scorer import ScoringAgent
agent = ScoringAgent()
candidate = {
    'skills': ['Python', 'SQL', 'Apache Spark'],
    'experience_years': 6,
    'education': \"Bachelor's\",
    'location': 'Remote',
    'completeness_score': 90,
    'is_suspicious': False,
    'recency_bonus': 1.0
}
jd = {
    'required_skills': ['Python', 'SQL', 'Apache Spark', 'AWS'],
    'min_experience_years': 4,
    'education': \"Bachelor's\",
    'location': 'Remote'
}
print(agent.score(candidate, jd))
"
```

---

### Agent 3 — Outreach (`agents/agent3_outreach.py`)

**What it does:** Generates personalized email templates for shortlisted, rejected, or interview-stage candidates.

**Templates available:** `shortlist`, `rejection`, `interview`, `followup`

**Run directly:**
```bash
python -c "
from agents.agent3_outreach import OutreachAgent
agent = OutreachAgent()
email = agent.generate_email(
    candidate={'name': 'Priya Sharma', 'email': 'priya@example.com', 'final_score': 87},
    jd={'title': 'Senior Data Engineer', 'company': 'Redrob Technologies'},
    template='shortlist'
)
print(email['subject'])
print(email['body'])
"
```

---

### Agent 4 — Bias Detector (`agents/agent4_bias.py`)

**What it does:** Checks that rankings are not influenced by gender, age, ethnicity, or location. Runs statistical parity checks across demographic groups.

**Run directly:**
```bash
python -c "
from agents.agent4_bias import BiasDetectorAgent
agent = BiasDetectorAgent()
result = agent.check(ranked_candidates=[...], protected_fields=['gender', 'age', 'ethnicity'])
print(result)
"
```

---

### Orchestrator (`agents/orchestrator.py`)

**What it does:** Coordinates all 4 agents in sequence. This is the main pipeline entry point.

**Run directly:**
```bash
python -c "
from agents.orchestrator import Orchestrator
orc = Orchestrator()
results = orc.run(
    jd_text='Senior Data Engineer with 4+ years Python, SQL experience. Remote. FinTech.',
    candidates=[...]   # list of candidate dicts
)
print(results)
"
```

---

## 9. Running the Tests

### Run all tests
```bash
pytest tests/ -v
```

### Run individual test files
```bash
pytest tests/test_parser.py  -v    # JD parser tests
pytest tests/test_scorer.py  -v    # Scoring engine tests
pytest tests/test_bias.py    -v    # Bias & fairness tests
pytest tests/test_outreach.py -v   # Email outreach tests
```

### Run with coverage report
```bash
pip install pytest-cov
pytest tests/ --cov=agents --cov-report=term-missing
```

### Expected output (all passing):
```
tests/test_parser.py    ......................    22 passed
tests/test_scorer.py    ........................................    40 passed
tests/test_bias.py      ...................................    35 passed
tests/test_outreach.py  .........................    25 passed
```

---

## 10. Running the Evaluation Notebook

```bash
# Install Jupyter if not installed
pip install jupyter

# Launch Jupyter
jupyter notebook scripts/evaluate.ipynb

# OR with JupyterLab
pip install jupyterlab
jupyter lab scripts/evaluate.ipynb
```

### What the notebook produces:
| Output | Description |
|--------|-------------|
| `eda_overview.png` | 6-chart EDA dashboard |
| `evaluation_dashboard.png` | NDCG, Precision@K, heatmap |
| `performance_benchmark.png` | Latency scaling chart |
| `result_output.csv` | Ranked candidates — submission asset |

### Run as a script (no UI needed):
```bash
pip install nbconvert
jupyter nbconvert --to notebook --execute scripts/evaluate.ipynb --output scripts/evaluate_output.ipynb
```

---

## 11. Common Errors & Fixes

### Error: `ModuleNotFoundError: No module named 'sentence_transformers'`
```bash
pip install sentence-transformers
```

### Error: `ModuleNotFoundError: No module named 'faiss'`
```bash
pip install faiss-cpu
# On GPU machine:
pip install faiss-gpu
```

### Error: `OSError: [E050] Can't find model 'en_core_web_sm'`
```bash
python -m spacy download en_core_web_sm
```

### Error: `FileNotFoundError: FAISS index not found: data/index/faiss_index.bin`
```bash
# Build the index first:
python scripts/embed_resumes.py --demo
```

### Error: `Connection refused` on port 5432 (PostgreSQL)
```bash
# Make sure Docker services are running:
docker compose up postgres redis -d
```

### Error: `docker compose` command not found
```bash
# Try with hyphen (older Docker):
docker-compose up --build
```

### Error: Port 8000 already in use
```bash
# Kill the process using port 8000:
lsof -ti:8000 | xargs kill -9   # Mac/Linux
netstat -ano | findstr :8000     # Windows (then taskkill /PID <pid> /F)
```

### Tests failing with `ImportError` on agents
```bash
# Make sure you're running pytest from the project root:
cd AI-Powered-Candidate-Ranking-Engine
pytest tests/ -v
```

---

## Quick Reference — Most Used Commands

```bash
# Setup
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Local run
python scripts/embed_resumes.py --demo
uvicorn api.main:app --reload --port 8000

# Docker run
docker compose up --build
docker compose --profile dev up --build    # with PgAdmin + Flower

# Tests
pytest tests/ -v
pytest tests/ --cov=agents --cov-report=term-missing

# Notebook
jupyter notebook scripts/evaluate.ipynb
```

---

*HireIQ — Black Panthers | Redrob Ideathon 2026*
