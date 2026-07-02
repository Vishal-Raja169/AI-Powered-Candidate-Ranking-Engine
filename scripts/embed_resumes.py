"""
embed_resumes.py
HireIQ — AI-Powered Candidate Ranking Engine
Team: Black Panthers | Redrob Ideathon 2026

Generates Sentence-BERT embeddings for candidate resumes/profiles
and stores them in a FAISS vector index for fast similarity retrieval.

Pipeline:
  Candidate Profiles (JSON/DB)
      ↓
  Text Serialization (profile → plain text)
      ↓
  Sentence-BERT Encoding (all-MiniLM-L6-v2)
      ↓
  FAISS Index (IndexFlatIP — cosine similarity via normalized vectors)
      ↓
  Saved: faiss_index.bin + candidate_metadata.json

Usage:
  python embed_resumes.py --input data/candidates.json --output data/
  python embed_resumes.py --input data/candidates.json --batch-size 64 --device cpu
"""

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Optional

import faiss
import numpy as np

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("embed_resumes")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_NAME      = "all-MiniLM-L6-v2"   # 384-dim, fast, no-GPU required
EMBEDDING_DIM   = 384
DEFAULT_BATCH   = 64
INDEX_FILE      = "faiss_index.bin"
METADATA_FILE   = "candidate_metadata.json"
EMBEDDING_FILE  = "candidate_embeddings.npy"


# ---------------------------------------------------------------------------
# 1. Profile → Text Serializer
# ---------------------------------------------------------------------------

def serialize_profile(candidate: dict) -> str:
    """
    Convert a candidate profile dict into a single plain-text string
    suitable for Sentence-BERT encoding.

    The text intentionally mirrors the structure of a JD so that
    cosine similarity between JD embedding and profile embedding is
    semantically meaningful.

    Args:
        candidate: dict with keys such as skills, experience_years,
                   education, seniority, domain, summary, etc.

    Returns:
        A clean, lowercased plain-text representation of the profile.
    """
    parts = []

    # Name / title
    if candidate.get("name"):
        parts.append(f"Candidate: {candidate['name']}")

    if candidate.get("seniority"):
        parts.append(f"Seniority: {candidate['seniority']}")

    # Skills
    skills = candidate.get("skills", [])
    if skills:
        parts.append(f"Skills: {', '.join(skills)}")

    # Experience
    exp = candidate.get("experience_years")
    if exp is not None:
        parts.append(f"Experience: {exp} years of professional experience")

    # Domain
    if candidate.get("domain"):
        parts.append(f"Domain: {candidate['domain']}")

    # Education
    if candidate.get("education"):
        parts.append(f"Education: {candidate['education']}")

    # Location
    if candidate.get("location"):
        parts.append(f"Location preference: {candidate['location']}")

    # Free-text summary / bio (highest signal weight for SBERT)
    if candidate.get("summary"):
        parts.append(f"Summary: {candidate['summary']}")

    if candidate.get("bio"):
        parts.append(f"Bio: {candidate['bio']}")

    # Previous job titles
    if candidate.get("job_titles"):
        titles = ", ".join(candidate["job_titles"])
        parts.append(f"Previous roles: {titles}")

    # Certifications
    if candidate.get("certifications"):
        certs = ", ".join(candidate["certifications"])
        parts.append(f"Certifications: {certs}")

    # Projects
    if candidate.get("projects"):
        projects = "; ".join(candidate["projects"])
        parts.append(f"Projects: {projects}")

    text = ". ".join(parts).strip()
    return text if text else "No profile information available."


# ---------------------------------------------------------------------------
# 2. Embedding Engine
# ---------------------------------------------------------------------------

class ResumeEmbedder:
    """
    Wraps Sentence-BERT (all-MiniLM-L6-v2) for resume embedding.

    Features:
    - Batch encoding with progress logging
    - L2 normalization for cosine similarity via dot product
    - FAISS IndexFlatIP index construction
    - Save / load index and metadata
    """

    def __init__(self, model_name: str = MODEL_NAME, device: str = "cpu"):
        self.model_name = model_name
        self.device     = device
        self.model      = None
        self._load_model()

    def _load_model(self):
        """Load Sentence-BERT model. Raises ImportError with install hint if missing."""
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading model: {self.model_name} on device={self.device}")
            t0 = time.time()
            self.model = SentenceTransformer(self.model_name, device=self.device)
            logger.info(f"Model loaded in {time.time() - t0:.2f}s")
        except ImportError:
            raise ImportError(
                "sentence-transformers not installed.\n"
                "Run: pip install sentence-transformers"
            )

    def encode(
        self,
        texts: list[str],
        batch_size: int = DEFAULT_BATCH,
        normalize: bool = True,
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Encode a list of texts into L2-normalized embedding vectors.

        Args:
            texts:         List of plain-text strings to encode.
            batch_size:    Number of texts per encoding batch.
            normalize:     If True, L2-normalize vectors (enables cosine via dot product).
            show_progress: Log progress every batch.

        Returns:
            np.ndarray of shape (N, EMBEDDING_DIM), dtype float32.
        """
        if not texts:
            raise ValueError("texts list is empty — nothing to encode.")

        logger.info(f"Encoding {len(texts)} profiles | batch_size={batch_size}")
        t0 = time.time()

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=normalize,   # L2-norm built-in
        )

        elapsed = time.time() - t0
        logger.info(
            f"Encoding complete: {len(texts)} profiles in {elapsed:.2f}s "
            f"({elapsed / len(texts) * 1000:.1f}ms/profile)"
        )
        return embeddings.astype(np.float32)

    # ------------------------------------------------------------------
    # FAISS Index
    # ------------------------------------------------------------------

    @staticmethod
    def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
        """
        Build a FAISS IndexFlatIP (inner-product) index.

        Because embeddings are L2-normalized, inner product == cosine similarity.
        This allows exact nearest-neighbor search in O(N*d) — no approximation,
        which is acceptable for up to ~500K candidates on CPU.

        Args:
            embeddings: (N, D) float32 array of normalized vectors.

        Returns:
            Populated faiss.IndexFlatIP instance.
        """
        dim   = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        logger.info(f"FAISS index built: {index.ntotal} vectors | dim={dim}")
        return index

    @staticmethod
    def save_index(index: faiss.IndexFlatIP, path: str):
        """Persist FAISS index to disk."""
        faiss.write_index(index, path)
        size_mb = os.path.getsize(path) / (1024 * 1024)
        logger.info(f"FAISS index saved: {path} ({size_mb:.2f} MB)")

    @staticmethod
    def load_index(path: str) -> faiss.IndexFlatIP:
        """Load FAISS index from disk."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"FAISS index not found: {path}")
        index = faiss.read_index(path)
        logger.info(f"FAISS index loaded: {index.ntotal} vectors from {path}")
        return index

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    @staticmethod
    def save_metadata(candidates: list[dict], path: str):
        """
        Save candidate metadata alongside the FAISS index so that
        search results can be mapped back to candidate records.

        Stores: candidate_id, name, email, skills (first 10), experience_years,
                education, location, seniority — stripped of PII beyond email.
        """
        metadata = []
        for i, c in enumerate(candidates):
            metadata.append({
                "faiss_index":      i,
                "candidate_id":     c.get("candidate_id", f"C{i:04d}"),
                "name":             c.get("name", ""),
                "email":            c.get("email", ""),
                "skills":           c.get("skills", [])[:10],
                "experience_years": c.get("experience_years"),
                "education":        c.get("education"),
                "seniority":        c.get("seniority"),
                "location":         c.get("location"),
                "domain":           c.get("domain"),
            })
        with open(path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        logger.info(f"Metadata saved: {path} ({len(metadata)} records)")

    @staticmethod
    def load_metadata(path: str) -> list[dict]:
        """Load candidate metadata from JSON."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Metadata file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        logger.info(f"Metadata loaded: {len(metadata)} records from {path}")
        return metadata


# ---------------------------------------------------------------------------
# 3. JD Query Embedding (for retrieval)
# ---------------------------------------------------------------------------

def embed_jd(jd: dict, embedder: ResumeEmbedder) -> np.ndarray:
    """
    Serialize and embed a Job Description for similarity search.

    Args:
        jd:       Job description dict (same schema as candidates).
        embedder: Loaded ResumeEmbedder instance.

    Returns:
        (1, EMBEDDING_DIM) float32 array, L2-normalized.
    """
    jd_text = serialize_jd(jd)
    logger.info(f"Embedding JD: '{jd.get('title', 'Untitled')}'")
    embedding = embedder.encode([jd_text], show_progress=False)
    return embedding


def serialize_jd(jd: dict) -> str:
    """Serialize JD dict to plain text for embedding."""
    parts = []
    if jd.get("title"):
        parts.append(f"Job title: {jd['title']}")
    if jd.get("seniority"):
        parts.append(f"Seniority: {jd['seniority']}")
    if jd.get("required_skills"):
        parts.append(f"Required skills: {', '.join(jd['required_skills'])}")
    if jd.get("nice_to_have"):
        parts.append(f"Nice to have: {', '.join(jd['nice_to_have'])}")
    if jd.get("min_experience_years") is not None:
        parts.append(f"Minimum experience: {jd['min_experience_years']} years")
    if jd.get("education"):
        parts.append(f"Education: {jd['education']}")
    if jd.get("domain"):
        parts.append(f"Domain: {jd['domain']}")
    if jd.get("location"):
        parts.append(f"Location: {jd['location']}")
    if jd.get("description"):
        parts.append(f"Description: {jd['description']}")
    return ". ".join(parts)


# ---------------------------------------------------------------------------
# 4. Retrieval Helper
# ---------------------------------------------------------------------------

def retrieve_top_k(
    jd_embedding: np.ndarray,
    index: faiss.IndexFlatIP,
    metadata: list[dict],
    k: int = 500,
) -> list[dict]:
    """
    Run FAISS similarity search and return top-K candidates.

    Args:
        jd_embedding: (1, D) normalized JD embedding.
        index:        Populated FAISS index.
        metadata:     List of candidate metadata dicts.
        k:            Number of candidates to retrieve (default 500).

    Returns:
        List of dicts: candidate metadata + similarity_score.
    """
    k = min(k, index.ntotal)
    distances, indices = index.search(jd_embedding, k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx == -1:
            continue
        candidate = metadata[idx].copy()
        candidate["similarity_score"] = round(float(dist), 4)
        results.append(candidate)

    logger.info(f"Retrieved {len(results)} candidates (top-{k})")
    return results


# ---------------------------------------------------------------------------
# 5. Main Pipeline
# ---------------------------------------------------------------------------

def run_embedding_pipeline(
    input_path: str,
    output_dir:  str,
    batch_size:  int = DEFAULT_BATCH,
    device:      str = "cpu",
    model_name:  str = MODEL_NAME,
    save_npy:    bool = True,
):
    """
    Full embedding pipeline:
      1. Load candidate profiles from JSON
      2. Serialize each profile to plain text
      3. Encode with Sentence-BERT
      4. Build FAISS index
      5. Save index, metadata, and (optionally) raw embeddings

    Args:
        input_path:  Path to candidates JSON file.
        output_dir:  Directory to save index, metadata, embeddings.
        batch_size:  SBERT encoding batch size.
        device:      'cpu' or 'cuda'.
        model_name:  Sentence-BERT model name.
        save_npy:    Whether to save raw embeddings as .npy file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Load candidates ---
    logger.info(f"Loading candidates from: {input_path}")
    with open(input_path, "r", encoding="utf-8") as f:
        candidates = json.load(f)

    if not isinstance(candidates, list):
        candidates = candidates.get("candidates", [])

    logger.info(f"Loaded {len(candidates)} candidate profiles")

    if not candidates:
        raise ValueError("No candidates found in input file.")

    # --- Serialize ---
    logger.info("Serializing profiles to plain text ...")
    texts = [serialize_profile(c) for c in candidates]
    logger.info(f"Sample serialized profile:\n  {texts[0][:200]}...")

    # --- Embed ---
    embedder   = ResumeEmbedder(model_name=model_name, device=device)
    embeddings = embedder.encode(texts, batch_size=batch_size)

    logger.info(f"Embedding matrix shape: {embeddings.shape}")

    # --- FAISS Index ---
    index = embedder.build_faiss_index(embeddings)

    # --- Save ---
    index_path    = str(output_dir / INDEX_FILE)
    metadata_path = str(output_dir / METADATA_FILE)

    embedder.save_index(index, index_path)
    embedder.save_metadata(candidates, metadata_path)

    if save_npy:
        npy_path = str(output_dir / EMBEDDING_FILE)
        np.save(npy_path, embeddings)
        logger.info(f"Raw embeddings saved: {npy_path}")

    logger.info("=" * 55)
    logger.info("  Embedding pipeline complete")
    logger.info(f"  Candidates indexed : {index.ntotal}")
    logger.info(f"  Embedding dim      : {embeddings.shape[1]}")
    logger.info(f"  Index file         : {index_path}")
    logger.info(f"  Metadata file      : {metadata_path}")
    logger.info("=" * 55)

    return index, candidates


# ---------------------------------------------------------------------------
# 6. Demo: Synthetic Candidates (no external file needed)
# ---------------------------------------------------------------------------

def generate_demo_candidates(n: int = 50) -> list[dict]:
    """Generate synthetic candidates for testing the pipeline."""
    import random
    random.seed(42)

    ALL_SKILLS = [
        "Python", "SQL", "Apache Spark", "AWS", "Data Pipelines",
        "Kafka", "Airflow", "dbt", "Java", "Scala",
        "React", "Node.js", "Docker", "Kubernetes", "TensorFlow",
        "PostgreSQL", "Redis", "FastAPI", "MongoDB", "Pandas"
    ]
    EDUCATIONS  = ["High School", "Bachelor's", "Master's", "PhD"]
    LOCATIONS   = ["Remote", "Hybrid", "On-site"]
    SENIORITIES = ["Junior", "Mid", "Senior", "Lead"]
    DOMAINS     = ["FinTech", "HealthTech", "E-Commerce", "SaaS", "EdTech"]
    SUMMARIES   = [
        "Experienced data engineer with a passion for building robust pipelines.",
        "ML enthusiast with strong Python and cloud skills.",
        "Backend developer transitioning into data engineering.",
        "Senior engineer with expertise in distributed systems and Spark.",
        "Recent graduate with strong SQL and Python skills from internships.",
    ]

    candidates = []
    for i in range(1, n + 1):
        num_skills = random.randint(3, 10)
        candidates.append({
            "candidate_id":     f"C{i:04d}",
            "name":             f"Candidate {i}",
            "email":            f"candidate{i}@example.com",
            "skills":           random.sample(ALL_SKILLS, num_skills),
            "experience_years": random.randint(0, 15),
            "education":        random.choice(EDUCATIONS),
            "seniority":        random.choice(SENIORITIES),
            "location":         random.choice(LOCATIONS),
            "domain":           random.choice(DOMAINS),
            "summary":          random.choice(SUMMARIES),
            "certifications":   random.sample(["AWS-SAA", "GCP-DE", "Databricks", "CKA"], k=random.randint(0, 2)),
            "completeness_score": random.randint(60, 100),
            "is_suspicious":    False,
            "recency_bonus":    1.5 if random.randint(0, 15) <= 3 else 1.0,
        })
    return candidates


def run_demo():
    """
    Standalone demo: generate synthetic candidates, embed them,
    build a FAISS index, and run a sample JD query.
    """
    logger.info("Running HireIQ embed_resumes DEMO ...")

    # Generate synthetic candidates
    candidates = generate_demo_candidates(50)
    demo_input = "/tmp/demo_candidates.json"
    demo_output = "/tmp/hireiq_index/"

    with open(demo_input, "w") as f:
        json.dump(candidates, f, indent=2)
    logger.info(f"Demo candidates written to: {demo_input}")

    # Run full pipeline
    index, candidates_loaded = run_embedding_pipeline(
        input_path=demo_input,
        output_dir=demo_output,
        batch_size=32,
        device="cpu",
        save_npy=True,
    )

    # Load back and run a sample query
    embedder  = ResumeEmbedder()
    metadata  = ResumeEmbedder.load_metadata(f"{demo_output}/{METADATA_FILE}")
    index_out = ResumeEmbedder.load_index(f"{demo_output}/{INDEX_FILE}")

    sample_jd = {
        "title":               "Senior Data Engineer",
        "required_skills":     ["Python", "SQL", "Apache Spark", "AWS", "Data Pipelines"],
        "nice_to_have":        ["Kafka", "Airflow"],
        "min_experience_years": 4,
        "education":           "Bachelor's",
        "domain":              "FinTech",
        "location":            "Remote",
    }

    jd_embedding = embed_jd(sample_jd, embedder)
    top_k        = retrieve_top_k(jd_embedding, index_out, metadata, k=10)

    logger.info("\n=== TOP 10 CANDIDATES FOR JD ===")
    for i, c in enumerate(top_k, 1):
        logger.info(
            f"  #{i:>2} | {c['candidate_id']} | "
            f"Score: {c['similarity_score']:.4f} | "
            f"Skills: {', '.join(c['skills'][:4])}"
        )

    return top_k


# ---------------------------------------------------------------------------
# 7. CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="HireIQ — Resume Embedding Pipeline (Sentence-BERT + FAISS)"
    )
    parser.add_argument(
        "--input",  "-i",
        type=str,
        default=None,
        help="Path to candidates JSON file. If omitted, runs demo with synthetic data.",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="data/index/",
        help="Output directory for FAISS index and metadata (default: data/index/)",
    )
    parser.add_argument(
        "--batch-size", "-b",
        type=int,
        default=DEFAULT_BATCH,
        help=f"Encoding batch size (default: {DEFAULT_BATCH})",
    )
    parser.add_argument(
        "--device", "-d",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device for Sentence-BERT (default: cpu)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_NAME,
        help=f"Sentence-BERT model name (default: {MODEL_NAME})",
    )
    parser.add_argument(
        "--no-npy",
        action="store_true",
        help="Skip saving raw embeddings as .npy file",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo with 50 synthetic candidates",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.demo or args.input is None:
        run_demo()
    else:
        run_embedding_pipeline(
            input_path=args.input,
            output_dir=args.output,
            batch_size=args.batch_size,
            device=args.device,
            model_name=args.model,
            save_npy=not args.no_npy,
        )