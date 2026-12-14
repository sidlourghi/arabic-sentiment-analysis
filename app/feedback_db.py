"""SQLite-backed feedback store for the human-in-the-loop correction workflow: one local file, no server,
no account. Labels are stored as language-independent keys ('bad'/'neutral'/'good'), not display text."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "feedback.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS corrections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    comment TEXT NOT NULL,
    original_prediction TEXT NOT NULL,
    original_is_banded INTEGER NOT NULL,
    original_confidence REAL NOT NULL,
    corrected_label TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    reviewed_at TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_pending_comment ON corrections(comment) WHERE status = 'pending';
"""


def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)
    return conn


def submit_correction(comment, original_prediction, original_is_banded, original_confidence, corrected_label):
    """Insert a new pending correction, or update the existing pending one for the same comment (dedupe)."""
    now = datetime.now(UTC).isoformat()
    with connect() as conn:
        existing = conn.execute(
            "SELECT id FROM corrections WHERE comment = ? AND status = 'pending'", (comment,)
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE corrections SET corrected_label=?, original_prediction=?, original_is_banded=?, "
                "original_confidence=?, created_at=? WHERE id=?",
                (
                    corrected_label,
                    original_prediction,
                    int(original_is_banded),
                    original_confidence,
                    now,
                    existing[0],
                ),
            )
            return "updated"
        conn.execute(
            "INSERT INTO corrections "
            "(comment, original_prediction, original_is_banded, original_confidence, corrected_label, status, created_at) "
            "VALUES (?, ?, ?, ?, ?, 'pending', ?)",
            (
                comment,
                original_prediction,
                int(original_is_banded),
                original_confidence,
                corrected_label,
                now,
            ),
        )
        return "inserted"


def list_corrections(status):
    with connect() as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM corrections WHERE status = ? ORDER BY created_at DESC", (status,)
        ).fetchall()
        return [dict(r) for r in rows]


def set_status(correction_id, status):
    now = datetime.now(UTC).isoformat()
    with connect() as conn:
        conn.execute(
            "UPDATE corrections SET status=?, reviewed_at=? WHERE id=?", (status, now, correction_id)
        )


def counts():
    with connect() as conn:
        rows = conn.execute("SELECT status, COUNT(*) FROM corrections GROUP BY status").fetchall()
    result = {"pending": 0, "approved": 0, "rejected": 0}
    result.update(dict(rows))
    return result


def export_approved_df():
    """Approved corrections mapped to train.csv's schema (review, label, rating); 'neutral' is untrainable
    for this binary model and is excluded. Returns (dataframe, n_excluded_neutral)."""
    label_map = {"bad": 0, "good": 1}
    rows = list_corrections("approved")
    trainable = [r for r in rows if r["corrected_label"] in label_map]
    df = pd.DataFrame(
        {
            "review": [r["comment"] for r in trainable],
            "label": [label_map[r["corrected_label"]] for r in trainable],
            "rating": [None] * len(trainable),
        }
    )
    return df, len(rows) - len(trainable)
