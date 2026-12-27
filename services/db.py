"""SQLite persistence layer for application and outreach tracking."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator, Optional

import config

ALLOWED_STATUSES = (
    "drafted",
    "gmail_draft",
    "sent",
    "replied",
    "interview",
    "rejected",
    "archived",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    config.ensure_directories()
    conn = sqlite3.connect(str(config.DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create the applications table and run lightweight migrations for existing DBs."""
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS applications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                company_name TEXT NOT NULL,
                company_url TEXT NOT NULL,
                target_role TEXT DEFAULT '',
                recruiter_name TEXT DEFAULT '',
                recruiter_email TEXT DEFAULT '',
                recruiter_linkedin TEXT DEFAULT '',
                company_summary TEXT DEFAULT '',
                scraped_excerpt TEXT DEFAULT '',
                tailored_json TEXT DEFAULT '{}',
                selected_projects TEXT DEFAULT '[]',
                tex_filename TEXT DEFAULT '',
                pdf_filename TEXT DEFAULT '',
                page_count INTEGER,
                one_page_valid INTEGER DEFAULT 0,
                ats_score_pct INTEGER,
                ats_json TEXT DEFAULT '{}',
                email_subject TEXT DEFAULT '',
                email_body TEXT DEFAULT '',
                linkedin_dm TEXT DEFAULT '',
                gmail_draft_id TEXT DEFAULT '',
                status TEXT NOT NULL DEFAULT 'drafted',
                notes TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        # Safe schema migration for existing v1 outreach.db files
        existing_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(applications)").fetchall()
        }
        if "ats_score_pct" not in existing_cols:
            conn.execute("ALTER TABLE applications ADD COLUMN ats_score_pct INTEGER")
        if "ats_json" not in existing_cols:
            conn.execute("ALTER TABLE applications ADD COLUMN ats_json TEXT DEFAULT '{}'")


def _row_to_dict(row: sqlite3.Row) -> dict:
    item = dict(row)
    try:
        item["selected_projects"] = json.loads(item.get("selected_projects") or "[]")
    except json.JSONDecodeError:
        item["selected_projects"] = []
    try:
        item["tailored_json"] = json.loads(item.get("tailored_json") or "{}")
    except json.JSONDecodeError:
        item["tailored_json"] = {}
    try:
        item["ats_json"] = json.loads(item.get("ats_json") or "{}")
    except json.JSONDecodeError:
        item["ats_json"] = {}
    item["one_page_valid"] = bool(item.get("one_page_valid"))
    return item


def create_application(data: dict) -> dict:
    now = _utc_now()
    status = data.get("status", "drafted")
    if status not in ALLOWED_STATUSES:
        status = "drafted"

    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO applications (
                company_name, company_url, target_role,
                recruiter_name, recruiter_email, recruiter_linkedin,
                company_summary, scraped_excerpt, tailored_json,
                selected_projects, tex_filename, pdf_filename,
                page_count, one_page_valid, ats_score_pct, ats_json,
                email_subject, email_body,
                linkedin_dm, gmail_draft_id, status, notes, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                data.get("company_name") or "Target Company",
                data.get("company_url") or "",
                data.get("target_role") or "",
                data.get("recruiter_name") or "",
                data.get("recruiter_email") or "",
                data.get("recruiter_linkedin") or "",
                data.get("company_summary") or "",
                (data.get("scraped_excerpt") or "")[:1500],
                json.dumps(data.get("tailored_json") or {}),
                json.dumps(data.get("selected_projects") or []),
                data.get("tex_filename") or "",
                data.get("pdf_filename") or "",
                data.get("page_count"),
                1 if data.get("one_page_valid") else 0,
                data.get("ats_score_pct"),
                json.dumps(data.get("ats_json") or {}),
                data.get("email_subject") or "",
                data.get("email_body") or "",
                data.get("linkedin_dm") or "",
                data.get("gmail_draft_id") or "",
                status,
                data.get("notes") or "",
                now,
                now,
            ),
        )
        row = conn.execute("SELECT * FROM applications WHERE id = ?", (cur.lastrowid,)).fetchone()
    return _row_to_dict(row)


def list_applications(status_filter: Optional[str] = None, search: Optional[str] = None) -> list[dict]:
    query = "SELECT * FROM applications WHERE 1=1"
    params: list = []

    if status_filter and status_filter in ALLOWED_STATUSES:
        query += " AND status = ?"
        params.append(status_filter)

    if search and search.strip():
        like = f"%{search.strip()}%"
        query += " AND (company_name LIKE ? OR target_role LIKE ? OR recruiter_name LIKE ? OR recruiter_email LIKE ?)"
        params.extend([like, like, like, like])

    query += " ORDER BY datetime(created_at) DESC, id DESC"
    with get_conn() as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_application(app_id: int) -> Optional[dict]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM applications WHERE id = ?", (app_id,)).fetchone()
    return _row_to_dict(row) if row else None


def update_application(app_id: int, updates: dict) -> Optional[dict]:
    allowed_fields = {
        "company_name",
        "target_role",
        "recruiter_name",
        "recruiter_email",
        "recruiter_linkedin",
        "email_subject",
        "email_body",
        "linkedin_dm",
        "gmail_draft_id",
        "tex_filename",
        "pdf_filename",
        "page_count",
        "one_page_valid",
        "ats_score_pct",
        "ats_json",
        "status",
        "notes",
        "tailored_json",
        "selected_projects",
    }

    sets = []
    params = []
    for key, val in updates.items():
        if key not in allowed_fields:
            continue
        if key == "status" and val not in ALLOWED_STATUSES:
            raise ValueError(f"Invalid status '{val}'. Allowed: {', '.join(ALLOWED_STATUSES)}")
        if key in ("tailored_json", "selected_projects", "ats_json"):
            val = json.dumps(val)
        elif key == "one_page_valid":
            val = 1 if val else 0
        sets.append(f"{key} = ?")
        params.append(val)

    if not sets:
        return get_application(app_id)

    sets.append("updated_at = ?")
    params.append(_utc_now())
    params.append(app_id)

    with get_conn() as conn:
        conn.execute(f"UPDATE applications SET {', '.join(sets)} WHERE id = ?", params)
        row = conn.execute("SELECT * FROM applications WHERE id = ?", (app_id,)).fetchone()
    return _row_to_dict(row) if row else None


def delete_application(app_id: int) -> bool:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM applications WHERE id = ?", (app_id,))
        return cur.rowcount > 0


def get_stats() -> dict:
    with get_conn() as conn:
        total = conn.execute("SELECT COUNT(*) FROM applications").fetchone()[0]
        by_status_rows = conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM applications GROUP BY status"
        ).fetchall()
        one_page_cnt = conn.execute(
            "SELECT COUNT(*) FROM applications WHERE one_page_valid = 1"
        ).fetchone()[0]
        compiled_cnt = conn.execute(
            "SELECT COUNT(*) FROM applications WHERE page_count IS NOT NULL"
        ).fetchone()[0]
        draft_cnt = conn.execute(
            "SELECT COUNT(*) FROM applications WHERE gmail_draft_id != ''"
        ).fetchone()[0]
        avg_ats_row = conn.execute(
            "SELECT AVG(ats_score_pct) FROM applications WHERE ats_score_pct IS NOT NULL"
        ).fetchone()[0]

    by_status = {s: 0 for s in ALLOWED_STATUSES}
    for row in by_status_rows:
        by_status[row["status"]] = row["cnt"]

    return {
        "total": total,
        "by_status": by_status,
        "gmail_drafts_created": draft_cnt,
        "compiled_count": compiled_cnt,
        "one_page_valid_count": one_page_cnt,
        "one_page_rate": round((one_page_cnt / compiled_cnt) * 100) if compiled_cnt else None,
        "avg_ats_score": round(avg_ats_row) if avg_ats_row is not None else None,
    }
