"""
Semantic Entropy Demo — FastAPI Backend
Run with: uvicorn main:app --host 0.0.0.0 --port 8000
"""

import math
import json
import joblib
import numpy as np
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import lightgbm as lgb

# ── Paths ─────────────────────────────────────────────────────────────────────
ARTIFACTS_DIR = Path("/home/mehluli/ml-project/artifacts/medmcqa_pipeline")

STAGE3_PATH   = ARTIFACTS_DIR / "stage3_entropy.json"
STAGE4_PATH   = ARTIFACTS_DIR / "stage4_results.json"
LR_MODEL_PATH = ARTIFACTS_DIR / "lr_model.joblib"
LGBM_PATH     = ARTIFACTS_DIR / "lgbm_v2.txt"

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="Semantic Entropy Demo", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load models and data at startup ───────────────────────────────────────────
print("Loading models and data...")

def sanitise(obj):
    """Recursively replace nan/inf with None so JSON serialization never fails."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: sanitise(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitise(v) for v in obj]
    return obj

lr_model = joblib.load(LR_MODEL_PATH)
print("  Logistic Regression loaded.")

lgbm_booster = lgb.Booster(model_file=str(LGBM_PATH))
print("  LightGBM loaded.")

embedder = SentenceTransformer(
    "pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb"
)
print("  Embedder loaded.")

with open(STAGE3_PATH) as f:
    stage3_records = sanitise(json.load(f))
print(f"  Stage 3 records loaded: {len(stage3_records)}")

with open(STAGE4_PATH) as f:
    stage4_data = sanitise(json.load(f))
stage4_records = {r["id"]: r for r in stage4_data["records"]}
print(f"  Stage 4 records loaded: {len(stage4_records)}")

# Build a fast lookup by id
records_by_id = {r["id"]: r for r in stage3_records}

print("All assets loaded. Server ready.\n")

# ── Helpers ───────────────────────────────────────────────────────────────────
COSINE_THRESHOLD = 0.80


def cluster_samples(texts: list[str], threshold: float) -> list[int]:
    embeddings = embedder.encode(texts, normalize_embeddings=True)
    n = len(embeddings)
    cluster_assignments = [-1] * n
    centroids = []

    for i in range(n):
        if not centroids:
            cluster_assignments[i] = 0
            centroids.append(embeddings[i].copy())
            continue

        centroid_matrix = np.stack(centroids)
        sims = cosine_similarity([embeddings[i]], centroid_matrix)[0]
        best_match = int(np.argmax(sims))

        if sims[best_match] >= threshold:
            cluster_assignments[i] = best_match
            members = [j for j in range(i) if cluster_assignments[j] == best_match]
            members.append(i)
            centroids[best_match] = embeddings[members].mean(axis=0)
        else:
            new_id = len(centroids)
            cluster_assignments[i] = new_id
            centroids.append(embeddings[i].copy())

    return cluster_assignments


def calculate_semantic_entropy(
    cluster_assignments: list[int],
    answer_logprobs: list[float],
) -> dict:
    log_probs = np.array(answer_logprobs, dtype=np.float64)
    log_probs -= log_probs.max()
    probs = np.exp(log_probs)
    probs /= probs.sum()

    unique_clusters = sorted(set(cluster_assignments))
    cluster_probs = {}
    for c in unique_clusters:
        indices = [i for i, a in enumerate(cluster_assignments) if a == c]
        cluster_probs[c] = float(probs[indices].sum())

    se = -sum(p * np.log(p + 1e-12) for p in cluster_probs.values())
    agreement_rate = max(cluster_probs.values())

    return {
        "semantic_entropy": float(se),
        "n_clusters": len(unique_clusters),
        "agreement_rate": float(agreement_rate),
        "cluster_probs": cluster_probs,
    }


def build_features(
    semantic_entropy: float,
    agreement_rate: float,
    answer_logprob_mean: float,
) -> np.ndarray:
    return np.array(
        [[semantic_entropy, agreement_rate, answer_logprob_mean]],
        dtype=np.float32,
    )


def get_confidence(features: np.ndarray) -> float:
    return float(lr_model.predict_proba(features)[0][1])


def abstention_decision(confidence: float, threshold: float) -> dict:
    if confidence >= threshold:
        return {"abstain": False, "reason": None}
    gap = threshold - confidence
    if gap < 0.1:
        reason = "Confidence is just below your threshold."
    elif gap < 0.2:
        reason = "The model produced multiple distinct answer clusters."
    else:
        reason = "High semantic uncertainty — answers varied significantly across samples."
    return {"abstain": True, "reason": reason}


# ── Request / Response models ──────────────────────────────────────────────────
class PredictRequest(BaseModel):
    question_id: int
    threshold: float = 0.5


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/api/health")
def health():
    return {"status": "ok", "n_records": len(stage3_records)}


@app.get("/api/questions")
def list_questions():
    """
    Return a lightweight list of all questions for the frontend dropdown.
    """
    questions = []
    for r in stage3_records:
        questions.append({
            "id":      r["id"],
            "subject": r["subject"],
            "topic":   r["topic"],
            "question": r["question"][:120] + "..."
            if len(r["question"]) > 120
            else r["question"],
        })
    return {"questions": questions}


@app.post("/api/predict")
def predict(req: PredictRequest):
    """
    Given a question ID and abstention threshold, return the full
    uncertainty breakdown and abstention decision.
    """
    record = records_by_id.get(req.question_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Question ID {req.question_id} not found.")

    if not (0.0 < req.threshold < 1.0):
        raise HTTPException(status_code=422, detail="Threshold must be between 0 and 1.")

    samples   = record["samples"]
    texts     = [s["text"] for s in samples]
    logprobs  = [s["answer_logprob"] for s in samples]
    answers   = [s["predicted_answer"] for s in samples]

    # Recompute clustering and entropy with the stored data
    cluster_assignments = cluster_samples(texts, COSINE_THRESHOLD)
    entropy_info        = calculate_semantic_entropy(cluster_assignments, logprobs)

    # Majority vote answer
    majority_answer = Counter(answers).most_common(1)[0][0]
    answer_logprob_mean = float(np.mean(logprobs))

    # Build features and get confidence
    features   = build_features(
        entropy_info["semantic_entropy"],
        entropy_info["agreement_rate"],
        answer_logprob_mean,
    )
    confidence = get_confidence(features)
    decision   = abstention_decision(confidence, req.threshold)

    # Build per-sample payload for the frontend
    samples_payload = []
    for i, s in enumerate(samples):
        samples_payload.append({
            "index":            i,
            "text":             s["text"],
            "predicted_answer": s["predicted_answer"],
            "answer_confidence": round(s["answer_confidence"], 4),
            "cluster":          cluster_assignments[i],
        })

    # Cluster summary
    cluster_summary = []
    for c_id in sorted(set(cluster_assignments)):
        members = [i for i, a in enumerate(cluster_assignments) if a == c_id]
        member_answers = [answers[i] for i in members]
        dominant = Counter(member_answers).most_common(1)[0][0]
        cluster_summary.append({
            "cluster_id":    c_id,
            "size":          len(members),
            "dominant_answer": dominant,
            "probability":   round(entropy_info["cluster_probs"][c_id], 4),
            "sample_indices": members,
        })

    return sanitise({
        "question": {
            "id":             record["id"],
            "text":           record["question"],
            "subject":        record["subject"],
            "topic":          record["topic"],
            "correct_option": record["correct_option"],
            "options": {
                "A": record.get("opa", ""),
                "B": record.get("opb", ""),
                "C": record.get("opc", ""),
                "D": record.get("opd", ""),
            },
        },
        "uncertainty": {
            "semantic_entropy":    round(entropy_info["semantic_entropy"], 4),
            "n_clusters":          entropy_info["n_clusters"],
            "agreement_rate":      round(entropy_info["agreement_rate"], 4),
            "answer_logprob_mean": round(answer_logprob_mean, 4),
            "confidence":          round(confidence, 4),
        },
        "decision": {
            "majority_answer": majority_answer,
            "abstain":         decision["abstain"],
            "reason":          decision["reason"],
            "threshold":       req.threshold,
        },
        "samples":  samples_payload,
        "clusters": cluster_summary,
    })