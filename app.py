"""
Quiz App — Flask backend
Datasets: ML/DS Interview + Engineering Aptitude
Persistence: SQLite (local, single-user)
"""

import csv
import hashlib
import json
import os
import random
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

from flask import Flask, g, jsonify, render_template, request

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"
DB_PATH = BASE_DIR / "quiz_history.db"

app = Flask(__name__)
app.config["SECRET_KEY"] = "local-only-no-auth"

# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------

def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(str(DB_PATH))
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA journal_mode=WAL")
    return g.db


@app.teardown_appcontext
def close_db(exc):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    db = sqlite3.connect(str(DB_PATH))
    db.executescript("""
        CREATE TABLE IF NOT EXISTS attempts (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id  TEXT NOT NULL,
            dataset     TEXT NOT NULL,
            topic       TEXT,
            question_id TEXT NOT NULL,
            correct     INTEGER NOT NULL,   -- 1 or 0
            timestamp   TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_attempts_session ON attempts(session_id);
        CREATE INDEX IF NOT EXISTS idx_attempts_dataset ON attempts(dataset);
        CREATE INDEX IF NOT EXISTS idx_attempts_topic   ON attempts(topic);

        CREATE TABLE IF NOT EXISTS flashcard_progress (
            card_id       TEXT PRIMARY KEY,
            status        TEXT NOT NULL DEFAULT 'unseen',  -- unseen, reviewing, mastered
            times_seen    INTEGER DEFAULT 0,
            last_seen     TEXT
        );
    """)
    db.close()


# ---------------------------------------------------------------------------
# Dataset loading & normalisation
# ---------------------------------------------------------------------------

def _read_csv(path: Path, delimiter=","):
    """Read a CSV/semicolon-delimited file, return list of dicts."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        # Sniff delimiter if needed
        sample = f.read(2048)
        f.seek(0)
        if delimiter == "auto":
            if sample.count(";") > sample.count(","):
                delimiter = ";"
            else:
                delimiter = ","
        reader = csv.DictReader(f, delimiter=delimiter)
        return list(reader)


def _normalise_ml(rows):
    """
    ML dataset: id, question, difficulty, category, date
    Open-ended questions — no options. We treat them as 'self-assess' flashcards.
    """
    questions = []
    for row in rows:
        q_text = row.get("question", "").strip()
        if not q_text:
            continue
        # Remove the "(Sample N)" suffix if present — it's noise
        if "(Sample " in q_text:
            q_text = q_text[:q_text.rfind("(Sample ")].strip()
        questions.append({
            "id": row.get("id", str(random.randint(10000, 99999))),
            "question": q_text,
            "options": None,  # open-ended
            "answer": None,   # self-assess
            "topic": row.get("category", "General").strip(),
            "difficulty": row.get("difficulty", "Medium").strip(),
            "type": "open",
        })
    return questions


def _normalise_aptitude(rows, source_label="General Aptitude"):
    """
    Aptitude datasets share: Question;Option A;Option B;Option C;Option D;Answer
    Answer is a letter (A/B/C/D).
    """
    questions = []
    for idx, row in enumerate(rows):
        q_text = row.get("Question", "").strip()
        if not q_text:
            continue
        options = {
            "A": row.get("Option A", "").strip(),
            "B": row.get("Option B", "").strip(),
            "C": row.get("Option C", "").strip(),
            "D": row.get("Option D", "").strip(),
        }
        correct = row.get("Answer", "").strip().upper()
        # Derive a simple topic from the source file
        questions.append({
            "id": f"{source_label.lower().replace(' ', '_')}_{idx}",
            "question": q_text,
            "options": options,
            "answer": correct,
            "topic": source_label,
            "difficulty": "Medium",  # not provided in aptitude CSVs
            "type": "mcq",
        })
    return questions


# Global question pools — loaded once on startup
DATASETS: dict[str, list[dict]] = {}

# ---------------------------------------------------------------------------
# ML Flashcard concept hints — one per unique question stem
# ---------------------------------------------------------------------------
ML_FLASHCARD_HINTS = {
    "What is your favorite machine learning algorithm and why":
        "Pick ONE algorithm you truly understand. Structure: (1) Name it, (2) How it works in 2 sentences, (3) When to use it — data size, problem type, interpretability, (4) Strengths vs weaknesses. Safe picks: Random Forest (versatile, handles mixed features), XGBoost (best tabular performance), Logistic Regression (interpretable baseline).",
    "What is the bias-variance tradeoff":
        "Total error = Bias² + Variance + Irreducible noise. Bias = error from overly simple assumptions (underfitting). Variance = error from sensitivity to training data (overfitting). As complexity ↑: bias ↓, variance ↑. Tools to balance: regularization, cross-validation, ensemble methods (bagging reduces variance, boosting reduces bias).",
    "What are the key differences between classification and regression":
        "Classification: discrete output (labels/classes). Metrics: accuracy, precision, recall, F1, AUC-ROC. Algorithms: logistic regression, SVM, decision trees. Regression: continuous output (numbers). Metrics: MSE, RMSE, MAE, R². Algorithms: linear regression, SVR, random forest regressor. Loss functions differ: cross-entropy vs MSE.",
    "What is principal component analysis (PCA)":
        "Unsupervised dimensionality reduction. Finds orthogonal directions (principal components) of maximum variance. Steps: (1) Standardize data, (2) Compute covariance matrix, (3) Eigendecomposition, (4) Select top-k eigenvectors. Use when: high-dimensional data, multicollinearity, visualization. Limitation: linear only, loses interpretability. Variance explained ratio guides k selection.",
    "How would you optimize a machine learning model":
        "Systematic approach: (1) Better data — more samples, feature engineering, handle class imbalance, (2) Feature selection — remove noise features, (3) Hyperparameter tuning — grid search, random search, Bayesian optimization, (4) Regularization — L1/L2, dropout, (5) Algorithm selection — try multiple, (6) Ensemble — stack or blend models, (7) Cross-validation to validate improvements.",
    "Can you explain the concept of gradient descent":
        "Iterative optimization to minimize a loss function. Computes gradient (slope) of loss w.r.t. parameters, then updates: θ = θ - α·∇L. α = learning rate (too high → diverge, too low → slow). Variants: Batch GD (full dataset per step), SGD (one sample), Mini-batch (best of both). Advanced: Adam, RMSprop add momentum and adaptive learning rates. Converges at local minimum.",
    "Describe the process of feature selection":
        "Three approaches: (1) Filter methods — statistical tests (correlation, chi-squared, mutual information) independent of model, fast but naive. (2) Wrapper methods — forward/backward selection, RFE — uses model performance, accurate but expensive. (3) Embedded methods — L1 regularization (Lasso), tree-based importance — built into training. Goal: remove noise, reduce overfitting, speed up training.",
    "What metrics would you use to evaluate a regression model":
        "MSE (Mean Squared Error) — penalizes large errors heavily. RMSE — same units as target, interpretable. MAE (Mean Absolute Error) — robust to outliers. R² — proportion of variance explained (1 = perfect, 0 = mean baseline). Adjusted R² — penalizes extra features. MAPE — percentage error, good for business context. Always compare against a baseline (mean predictor).",
    "What is the difference between bagging and boosting":
        "Bagging: trains models in PARALLEL on bootstrap samples, then averages (regression) or votes (classification). Reduces variance. Example: Random Forest. Boosting: trains models SEQUENTIALLY, each correcting predecessor's errors via weighted samples. Reduces bias. Examples: AdaBoost, Gradient Boosting, XGBoost. Bagging = less overfitting risk. Boosting = higher accuracy but can overfit.",
    "What are the advantages of ensemble methods":
        "(1) Improved accuracy — combining diverse models outperforms individuals. (2) Reduced variance — averaging cancels out noise (bagging). (3) Reduced bias — sequential correction (boosting). (4) Robustness — less sensitive to outliers and noise. (5) Flexibility — can combine different algorithm types (stacking). Tradeoff: less interpretable, higher compute cost. Key: base learners must be diverse.",
    "How would you explain the concept of overfitting":
        "Model learns noise in training data instead of true patterns. Signs: high training accuracy, low test accuracy (large gap). Causes: too complex model, too little data, noisy features. Fixes: (1) More training data, (2) Regularization (L1/L2, dropout), (3) Simpler model, (4) Cross-validation, (5) Early stopping, (6) Feature selection, (7) Data augmentation.",
    "How does a neural network work":
        "Architecture: input layer → hidden layers → output layer. Each neuron: z = Σ(wᵢxᵢ) + b, then a = activation(z). Training: (1) Forward pass — compute predictions, (2) Loss — compare to targets, (3) Backpropagation — compute gradients via chain rule, (4) Update weights — gradient descent. Activation functions add non-linearity (ReLU, sigmoid). Universal approximation theorem: can learn any function.",
    "What is regularization and why is it important":
        "Technique to prevent overfitting by adding a penalty term to the loss function. L1 (Lasso): penalty = λΣ|wᵢ|, drives weights to zero → feature selection. L2 (Ridge): penalty = λΣwᵢ², shrinks weights → simpler model. Elastic Net: combines both. In neural nets: dropout (randomly disable neurons), batch normalization, early stopping. λ controls regularization strength.",
    "Explain cross-validation and its purpose":
        "Technique to estimate model generalization. K-Fold: split data into k folds, train on k-1, test on 1, rotate k times, average scores. Prevents overfitting to a single train/test split. Variants: Stratified K-Fold (preserves class ratio), Leave-One-Out (k=n, expensive), Time-Series split (respects temporal order). Used for: model selection, hyperparameter tuning, reliable performance estimation.",
    "Explain the difference between L1 and L2 regularization":
        "L1 (Lasso): |w| penalty. Effect: drives some weights to exactly zero → automatic feature selection, sparse models. L2 (Ridge): w² penalty. Effect: shrinks all weights toward zero but never exactly zero, handles multicollinearity well. Geometric: L1 = diamond constraint (corners hit axes), L2 = circle constraint (smooth shrinkage). Elastic Net = α·L1 + (1-α)·L2, best of both.",
    "Describe the process of backpropagation":
        "Algorithm to compute gradients for neural network training. Steps: (1) Forward pass — compute output layer by layer. (2) Compute loss at output. (3) Backward pass — apply chain rule: ∂L/∂w = ∂L/∂a · ∂a/∂z · ∂z/∂w, propagating from output to input. (4) Update each weight: w = w - α·∂L/∂w. Key issues: vanishing/exploding gradients. Solutions: ReLU activation, batch normalization, skip connections (ResNet).",
    "What is the role of activation functions in deep learning":
        "Purpose: introduce non-linearity so network can learn complex patterns. Without them, stacked layers collapse to a single linear transformation. Common: ReLU (max(0,x)) — fast, avoids vanishing gradient but can 'die'. Sigmoid (1/(1+e⁻ˣ)) — output [0,1], good for probabilities but vanishing gradient. Tanh — output [-1,1]. Softmax — multi-class output. Leaky ReLU, GELU — modern improvements.",
    "How would you approach data cleaning for a large dataset":
        "Systematic pipeline: (1) Explore — shape, dtypes, summary stats, distributions. (2) Missing values — assess pattern (MCAR/MAR/MNAR), impute or drop. (3) Duplicates — identify and remove. (4) Outliers — IQR or z-score method, domain knowledge. (5) Data types — correct formats, parse dates. (6) Encoding — one-hot or label encoding for categoricals. (7) Scaling — StandardScaler or MinMaxScaler. (8) Validate — sanity checks, referential integrity.",
    "Describe a challenging machine learning project you have worked on":
        "Use STAR format: Situation (business problem, data constraints), Task (your specific role), Action (approach — EDA, feature engineering, model selection, iteration), Result (metrics, business impact). Mention: (1) What made it challenging — data quality, scale, domain complexity. (2) Key decisions and tradeoffs. (3) What you learned. Be specific with numbers. Show depth, not breadth.",
    "How do you handle missing values in a dataset":
        "First: understand the pattern — MCAR (random), MAR (depends on observed data), MNAR (depends on missing value itself). Approaches: (1) Deletion — listwise (drop rows) or pairwise. (2) Simple imputation — mean/median (numerical), mode (categorical). (3) Advanced — KNN imputation, MICE (iterative), regression imputation. (4) Indicator — add binary 'is_missing' feature. (5) Model-based — algorithms that handle missing values natively (XGBoost, LightGBM). Never impute target variable.",
}

def _get_card_id(text):
    """Stable short hash for a flashcard question."""
    return hashlib.md5(text.encode()).hexdigest()[:12]


def load_datasets():
    global DATASETS

    # --- ML/DS ---
    ml_path = DATA_DIR / "ML" / "coding_interview_question_bank.csv"
    if ml_path.exists():
        ml_rows = _read_csv(ml_path, delimiter=",")
        DATASETS["ml"] = _normalise_ml(ml_rows)
    else:
        DATASETS["ml"] = []

    # --- Aptitude (merge all 3 CSVs) ---
    apt_files = {
        "General Aptitude": DATA_DIR / "Aptitude" / "clean_general_aptitude_dataset.csv",
        "CSE / Technical": DATA_DIR / "Aptitude" / "cse_dataset.csv",
        "Logical Reasoning": DATA_DIR / "Aptitude" / "logical_reasoning_questions.csv",
    }
    apt_all = []
    for label, fpath in apt_files.items():
        if fpath.exists():
            rows = _read_csv(fpath, delimiter=";")
            apt_all.extend(_normalise_aptitude(rows, source_label=label))
    DATASETS["aptitude"] = apt_all


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/datasets")
def api_datasets():
    """Return available datasets and their topic lists."""
    info = {}
    for key, questions in DATASETS.items():
        topics = sorted(set(q["topic"] for q in questions))
        info[key] = {
            "count": len(questions),
            "topics": topics,
            "label": "ML / DS Interview" if key == "ml" else "Aptitude",
        }
    return jsonify(info)


@app.route("/api/quiz/start", methods=["POST"])
def api_quiz_start():
    """
    Start a quiz session.
    Body: { dataset: "ml"|"aptitude", topic: "all"|<topic>, count: 10 }
    Returns: session_id + first batch of question IDs (shuffled).
    """
    data = request.json or {}
    ds_key = data.get("dataset", "ml")
    topic = data.get("topic", "all")
    count = min(int(data.get("count", 10)), 200)  # cap

    pool = DATASETS.get(ds_key, [])
    if topic and topic != "all":
        pool = [q for q in pool if q["topic"] == topic]

    if not pool:
        return jsonify({"error": "No questions available"}), 400

    # Deduplicate by question text to avoid repeats within a session
    seen = set()
    unique = []
    for q in pool:
        if q["question"] not in seen:
            seen.add(q["question"])
            unique.append(q)
    pool = unique

    # Fetch already attempted questions to avoid repeating them
    db = get_db()
    attempted_rows = db.execute(
        "SELECT DISTINCT question_id FROM attempts WHERE dataset = ?", 
        (ds_key,)
    ).fetchall()
    attempted_ids = {r["question_id"] for r in attempted_rows}

    # Filter out attempted questions
    unattempted = [q for q in pool if q["id"] not in attempted_ids]

    # If all questions in this dataset/topic have been answered, reset (use full pool)
    if not unattempted:
        unattempted = pool

    selected = random.sample(unattempted, min(count, len(unattempted)))
    session_id = uuid.uuid4().hex[:12]

    return jsonify({
        "session_id": session_id,
        "questions": selected,
        "total": len(selected),
    })


@app.route("/api/quiz/submit", methods=["POST"])
def api_quiz_submit():
    """
    Log one answer attempt.
    Body: { session_id, dataset, question_id, topic, correct: true/false }
    """
    data = request.json or {}
    db = get_db()
    db.execute(
        "INSERT INTO attempts (session_id, dataset, topic, question_id, correct, timestamp) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (
            data.get("session_id", "unknown"),
            data.get("dataset", "unknown"),
            data.get("topic", ""),
            data.get("question_id", ""),
            1 if data.get("correct") else 0,
            datetime.now().isoformat(),
        ),
    )
    db.commit()
    return jsonify({"ok": True})


@app.route("/api/history/sessions")
def api_history_sessions():
    """Return past sessions with scores."""
    db = get_db()
    rows = db.execute("""
        SELECT
            session_id,
            dataset,
            COUNT(*) as total,
            SUM(correct) as score,
            MIN(timestamp) as started,
            MAX(timestamp) as ended
        FROM attempts
        GROUP BY session_id
        ORDER BY started DESC
        LIMIT 50
    """).fetchall()
    sessions = []
    for r in rows:
        sessions.append({
            "session_id": r["session_id"],
            "dataset": r["dataset"],
            "total": r["total"],
            "score": r["score"],
            "pct": round(r["score"] / r["total"] * 100) if r["total"] else 0,
            "started": r["started"],
            "ended": r["ended"],
        })
    return jsonify(sessions)


@app.route("/api/history/weak_topics")
def api_history_weak_topics():
    """Return per-topic accuracy across all sessions."""
    db = get_db()
    dataset_filter = request.args.get("dataset", None)

    if dataset_filter:
        rows = db.execute("""
            SELECT
                topic,
                COUNT(*) as total,
                SUM(correct) as score
            FROM attempts
            WHERE dataset = ?
            GROUP BY topic
            ORDER BY (CAST(SUM(correct) AS FLOAT) / COUNT(*)) ASC
        """, (dataset_filter,)).fetchall()
    else:
        rows = db.execute("""
            SELECT
                topic,
                COUNT(*) as total,
                SUM(correct) as score
            FROM attempts
            GROUP BY topic
            ORDER BY (CAST(SUM(correct) AS FLOAT) / COUNT(*)) ASC
        """).fetchall()

    topics = []
    for r in rows:
        topics.append({
            "topic": r["topic"],
            "total": r["total"],
            "score": r["score"],
            "pct": round(r["score"] / r["total"] * 100) if r["total"] else 0,
        })
    return jsonify(topics)


@app.route("/api/settings/reset", methods=["POST"])
def api_settings_reset():
    """Clear all history."""
    db = get_db()
    db.execute("DELETE FROM attempts")
    db.execute("DELETE FROM flashcard_progress")
    db.commit()
    return jsonify({"ok": True})


# ---------------------------------------------------------------------------
# Flashcard API
# ---------------------------------------------------------------------------

@app.route("/api/flashcards/deck")
def api_flashcards_deck():
    """Return deduplicated ML flashcards with concept hints and progress."""
    pool = DATASETS.get("ml", [])
    seen = {}
    for q in pool:
        if q["question"] not in seen:
            seen[q["question"]] = q

    cards = []
    for text, q in seen.items():
        cid = _get_card_id(text)
        hint = None
        for stem, h in ML_FLASHCARD_HINTS.items():
            if text.lower().startswith(stem.lower()[:40]):
                hint = h
                break
        cards.append({
            "id": cid,
            "question": text,
            "hint": hint or "Reflect on the core concept, key use cases, and common interview follow-ups.",
            "topic": q["topic"],
            "difficulty": q["difficulty"],
        })

    # Merge progress from DB
    db = get_db()
    rows = db.execute("SELECT * FROM flashcard_progress").fetchall()
    prog = {r["card_id"]: dict(r) for r in rows}
    for card in cards:
        p = prog.get(card["id"], {})
        card["status"] = p.get("status", "unseen")
        card["times_seen"] = p.get("times_seen", 0)

    # Sort: unseen first, then reviewing, then mastered
    order = {"unseen": 0, "reviewing": 1, "mastered": 2}
    cards.sort(key=lambda c: (order.get(c["status"], 0), c["times_seen"]))
    return jsonify(cards)


@app.route("/api/flashcards/rate", methods=["POST"])
def api_flashcards_rate():
    """Update flashcard progress. Body: { card_id, status: 'reviewing'|'mastered' }"""
    data = request.json or {}
    cid = data.get("card_id", "")
    status = data.get("status", "reviewing")
    if status not in ("unseen", "reviewing", "mastered"):
        status = "reviewing"

    db = get_db()
    existing = db.execute("SELECT * FROM flashcard_progress WHERE card_id = ?", (cid,)).fetchone()
    now = datetime.now().isoformat()
    if existing:
        db.execute(
            "UPDATE flashcard_progress SET status=?, times_seen=times_seen+1, last_seen=? WHERE card_id=?",
            (status, now, cid),
        )
    else:
        db.execute(
            "INSERT INTO flashcard_progress (card_id, status, times_seen, last_seen) VALUES (?,?,1,?)",
            (cid, status, now),
        )
    db.commit()
    return jsonify({"ok": True})


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    init_db()
    load_datasets()
    print(f"[Quiz App] ML questions: {len(DATASETS.get('ml', []))}")
    print(f"[Quiz App] Aptitude questions: {len(DATASETS.get('aptitude', []))}")
    print(f"[Quiz App] Starting on http://127.0.0.1:5000")
    app.run(debug=True, port=5000)
