"""RoleFit: Personal AI Resume Tailor & Outreach Assistant (Local + Hosted Beta Mode)."""

from __future__ import annotations

import io
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from flask import Flask, jsonify, render_template, request, send_from_directory

import config
from services import ai_tailor, db, gmail_service, profile_importer, resume_builder, scraper

app = Flask(__name__, template_folder=str(config.TEMPLATES_DIR))
app.config["SECRET_KEY"] = config.FLASK_SECRET_KEY

config.ensure_directories()
if not config.HOSTED_MODE:
    db.init_db()

_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_sample_master_data() -> dict:
    if config.SAMPLE_MASTER_DATA_PATH.exists():
        return json.loads(config.SAMPLE_MASTER_DATA_PATH.read_text(encoding="utf-8"))
    return {
        "profile": {"name": "Your Name", "email": "", "phone": "", "location": "", "linkedin": "", "github": "", "portfolio": "", "default_summary": ""},
        "education": [],
        "experience": [],
        "projects": [{"id": "proj_sample", "name": "Sample Project", "tagline": "", "url": "", "date": "", "tech_stack": ["Python"], "keywords": [], "bullets": ["Describe your project here via Smart Magic Import."]}],
        "skills": {"Programming": ["Python"]},
        "leadership": [],
        "achievements": [],
        "certifications": [],
    }


def _load_master_data() -> dict:
    if config.HOSTED_MODE:
        return _load_sample_master_data()
    if not config.MASTER_DATA_PATH.exists():
        raise FileNotFoundError(f"Master data file not found: {config.MASTER_DATA_PATH}")
    return json.loads(config.MASTER_DATA_PATH.read_text(encoding="utf-8"))


def _resolve_request_master_data(payload: Optional[dict] = None) -> dict:
    """In hosted mode, read per-user master_data from request payload; never touch personal disk file."""
    if config.HOSTED_MODE:
        candidate = (payload or {}).get("master_data")
        if isinstance(candidate, str) and candidate.strip():
            candidate = json.loads(candidate)
        if isinstance(candidate, dict) and candidate.get("profile") is not None:
            _validate_master_data(candidate)
            return candidate
        return _load_sample_master_data()
    return _load_master_data()


def _validate_master_data(data: dict) -> None:
    if not isinstance(data, dict):
        raise ValueError("Master data root must be a JSON object.")
    for key in ("profile", "projects", "skills"):
        if key not in data:
            raise ValueError(f"Missing required top-level key: '{key}'.")
    if not isinstance(data["projects"], list) or not data["projects"]:
        raise ValueError("'projects' must be a non-empty list.")


def _save_master_data(data: dict) -> None:
    _validate_master_data(data)
    if config.HOSTED_MODE:
        return
    tmp_path = config.MASTER_DATA_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(config.MASTER_DATA_PATH)


_MODEL_NAME_RE = re.compile(r"^[a-zA-Z0-9._\-]{3,80}$")


def _sanitize_model_name(raw_model: str) -> Optional[str]:
    model = (raw_model or "").strip()
    if model and _MODEL_NAME_RE.match(model):
        return model
    return None


def _resolve_ai_auth() -> tuple[Optional[dict], Optional[tuple]]:
    """Resolve Gemini API key & model for AI endpoints.

    Priority:
      1. User-supplied X-Gemini-API-Key header -> uses user key + allows X-Gemini-Model.
      2. Server BETA_GEMINI_API_KEY -> uses shared beta key, forces FREE_BETA_MODEL.
      3. Local GEMINI_API_KEY (only when HOSTED_MODE=false) -> uses local key & model.
      4. Otherwise HTTP 400 asking for an API key.
    """
    user_key = (request.headers.get("X-Gemini-API-Key") or "").strip()
    raw_model = (request.headers.get("X-Gemini-Model") or "").strip()
    user_model = _sanitize_model_name(raw_model)

    if user_key:
        return {
            "api_key": user_key,
            "model": user_model or config.FREE_BETA_MODEL,
            "using_beta_key": False,
        }, None

    if config.BETA_GEMINI_API_KEY:
        return {
            "api_key": config.BETA_GEMINI_API_KEY,
            "model": config.FREE_BETA_MODEL,
            "using_beta_key": True,
        }, None

    if not config.HOSTED_MODE and config.GEMINI_API_KEY:
        return {
            "api_key": config.GEMINI_API_KEY,
            "model": user_model or config.GEMINI_MODEL,
            "using_beta_key": False,
        }, None

    return None, (
        jsonify(
            {
                "ok": False,
                "error": (
                    "Missing Gemini API key. Open 'Use Your Own Key / Change Model' in the top bar "
                    "to add your free key from https://aistudio.google.com/apikey"
                ),
            }
        ),
        400,
    )


def _get_hosted_output_dir(run_id: Optional[str] = None) -> tuple[str, Path]:
    """Return a validated UUID-isolated output directory inside HOSTED_OUTPUT_ROOT."""
    rid = (run_id or "").strip().lower()
    if not _UUID_RE.match(rid):
        rid = str(uuid.uuid4())
    root = config.HOSTED_OUTPUT_ROOT.resolve()
    target = (root / rid).resolve()
    if root not in target.parents:
        raise ValueError("Invalid run_id.")
    target.mkdir(parents=True, exist_ok=True)
    return rid, target


def _artifact_urls(tex_filename: str, pdf_filename: Optional[str], run_id: Optional[str] = None) -> tuple[str, Optional[str]]:
    if config.HOSTED_MODE and run_id:
        tex_url = f"/hosted-output/{run_id}/{tex_filename}"
        pdf_url = f"/hosted-output/{run_id}/{pdf_filename}" if pdf_filename else None
        return tex_url, pdf_url
    tex_url = f"/output/{tex_filename}"
    pdf_url = f"/output/{pdf_filename}" if pdf_filename else None
    return tex_url, pdf_url


@app.errorhandler(404)
def handle_404(exc):
    if request.path.startswith("/api/"):
        return jsonify({"ok": False, "error": "Endpoint not found."}), 404
    return exc


@app.errorhandler(500)
def handle_500(exc):
    if request.path.startswith("/api/"):
        return jsonify({"ok": False, "error": f"Internal server error: {exc}"}), 500
    return exc


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/")
def index():
    return render_template("index.html", hosted_mode=config.HOSTED_MODE)


@app.route("/api/status", methods=["GET"])
def api_status():
    if config.HOSTED_MODE:
        sample = _load_sample_master_data()
        return jsonify(
            {
                "ok": True,
                "hosted_mode": True,
                "gemini": {
                    "configured": bool(config.BETA_GEMINI_API_KEY),
                    "byok": True,
                    "beta_key_enabled": bool(config.BETA_GEMINI_API_KEY),
                    "model": config.FREE_BETA_MODEL,
                },
                "tectonic": resume_builder.check_tectonic_status(),
                "gmail": {
                    "enabled": False,
                    "credentials_file_exists": False,
                    "token_file_exists": False,
                    "authorized": False,
                    "draft_only": True,
                },
                "master_data": {
                    "ok": True,
                    "project_count": len(sample.get("projects", [])),
                    "candidate_name": "",
                },
                "stats": {
                    "total": 0,
                    "by_status": {s: 0 for s in db.ALLOWED_STATUSES},
                    "gmail_drafts_created": 0,
                    "compiled_count": 0,
                    "one_page_valid_count": 0,
                    "one_page_rate": None,
                    "avg_ats_score": None,
                },
                "statuses": list(db.ALLOWED_STATUSES),
            }
        )

    master_ok = False
    project_count = 0
    candidate_name = ""
    try:
        master = _load_master_data()
        master_ok = True
        project_count = len(master.get("projects", []))
        candidate_name = master.get("profile", {}).get("name", "")
    except Exception:
        pass

    gmail_st = gmail_service.get_gmail_status()
    gmail_st["enabled"] = True

    return jsonify(
        {
            "ok": True,
            "hosted_mode": False,
            "gemini": {
                "configured": bool(config.GEMINI_API_KEY),
                "byok": False,
                "beta_key_enabled": bool(config.BETA_GEMINI_API_KEY),
                "model": config.GEMINI_MODEL,
            },
            "tectonic": resume_builder.check_tectonic_status(),
            "gmail": gmail_st,
            "master_data": {
                "ok": master_ok,
                "project_count": project_count,
                "candidate_name": candidate_name,
            },
            "stats": db.get_stats(),
            "statuses": list(db.ALLOWED_STATUSES),
        }
    )


@app.route("/api/master-data", methods=["GET"])
def api_get_master_data():
    try:
        data = _load_master_data()
        return jsonify({"ok": True, "data": data, "hosted_mode": config.HOSTED_MODE})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/api/master-data", methods=["PUT"])
def api_save_master_data():
    payload = request.get_json(silent=True)
    if not payload or "data" not in payload:
        return jsonify({"ok": False, "error": "Expected JSON body with 'data' field."}), 400
    try:
        data = payload["data"]
        if isinstance(data, str):
            data = json.loads(data)
        _save_master_data(data)
        msg = (
            "Validated for browser storage (Hosted Beta Mode)."
            if config.HOSTED_MODE
            else "master_data.json saved."
        )
        return jsonify({"ok": True, "message": msg, "data": data})
    except json.JSONDecodeError as exc:
        return jsonify({"ok": False, "error": f"Invalid JSON syntax: {exc}"}), 400
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/api/master/parse", methods=["POST"])
def api_master_parse():
    ai_auth, err_resp = _resolve_ai_auth()
    if err_resp:
        return err_resp
    payload = request.get_json(silent=True) or {}
    raw_text = (payload.get("raw_text") or "").strip()
    if not raw_text:
        return jsonify({"ok": False, "error": "Please paste some text to parse."}), 400
    try:
        existing = _resolve_request_master_data(payload)
        with ai_tailor.use_ai_context(**ai_auth):
            extracted = profile_importer.parse_unstructured_input(raw_text, existing)
        return jsonify({"ok": True, "extracted": extracted})
    except ai_tailor.BetaRateLimitError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 429
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": f"AI parsing failed: {exc}"}), 502


@app.route("/api/master/parse-files", methods=["POST"])
def api_master_parse_files():
    ai_auth, err_resp = _resolve_ai_auth()
    if err_resp:
        return err_resp

    uploaded = request.files.getlist("files[]") or request.files.getlist("files")
    if not uploaded:
        return jsonify({"ok": False, "error": "No files uploaded. Use field 'files[]'."}), 400

    try:
        file_pairs = [(f.filename or "", f.read()) for f in uploaded]
        combined_text, file_meta = profile_importer.combine_extracted_files(file_pairs)
        raw_master = request.form.get("master_data")
        existing = _resolve_request_master_data({"master_data": raw_master} if raw_master else None)
        with ai_tailor.use_ai_context(**ai_auth):
            extracted = profile_importer.parse_unstructured_input(combined_text, existing)
        return jsonify(
            {
                "ok": True,
                "files": file_meta,
                "char_count": len(combined_text),
                "extracted": extracted,
            }
        )
    except ai_tailor.BetaRateLimitError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 429
    except profile_importer.ImportSizeLimitError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 413
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Multi-file AI parsing failed: {exc}"}), 502


@app.route("/api/master/merge", methods=["POST"])
def api_master_merge():
    payload = request.get_json(silent=True) or {}
    extracted = payload.get("extracted")
    if not isinstance(extracted, dict):
        return jsonify({"ok": False, "error": "Expected JSON body with 'extracted' object."}), 400
    try:
        existing = _resolve_request_master_data(payload)
        merged, summary = profile_importer.merge_into_master(existing, extracted)
        _save_master_data(merged)
        return jsonify(
            {
                "ok": True,
                "message": "Merged in browser." if config.HOSTED_MODE else "Merged into data/master_data.json.",
                "summary": summary,
                "data": merged,
            }
        )
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Merge failed: {exc}"}), 500


MAX_RESUME_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
ALLOWED_RESUME_EXTENSIONS = {".pdf", ".docx", ".txt"}


def _extract_text_from_upload(file_storage) -> tuple[str, str]:
    """Validate size/type and extract plain text from .pdf, .docx, or .txt."""
    filename = (file_storage.filename or "").strip()
    if not filename:
        raise ValueError("No file selected.")
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_RESUME_EXTENSIONS:
        raise ValueError("Unsupported file type. Upload a .pdf, .docx, or .txt file.")

    raw_bytes = file_storage.read()
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    if len(raw_bytes) > MAX_RESUME_UPLOAD_BYTES:
        raise FileExistsError("File exceeds the 5 MB limit.")

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        text = "\n\n".join((page.extract_text() or "").strip() for page in reader.pages)
    elif ext == ".docx":
        import docx

        doc = docx.Document(io.BytesIO(raw_bytes))
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_txt = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
                if row_txt:
                    parts.append(row_txt)
        text = "\n".join(parts)
    else:
        text = raw_bytes.decode("utf-8", errors="replace")

    text = text.strip()
    if not text:
        raise ValueError("Could not extract any readable text from the uploaded file.")
    return filename, text


@app.route("/api/master-bank/upload-resume", methods=["POST"])
def api_master_bank_upload_resume():
    ai_auth, err_resp = _resolve_ai_auth()
    if err_resp:
        return err_resp
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "Missing file upload field 'file'."}), 400
    try:
        filename, resume_text = _extract_text_from_upload(request.files["file"])
        raw_master = request.form.get("master_data")
        current_master = _resolve_request_master_data({"master_data": raw_master} if raw_master else None)
        with ai_tailor.use_ai_context(**ai_auth):
            result = ai_tailor.extract_missing_master_data(resume_text, current_master)
        return jsonify(
            {
                "ok": True,
                "filename": filename,
                "char_count": len(resume_text),
                "diff": result["diff"],
                "summary_counts": result["summary_counts"],
                "model_used": result["model_used"],
            }
        )
    except ai_tailor.BetaRateLimitError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 429
    except FileExistsError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 413
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Resume sync extraction failed: {exc}"}), 502


@app.route("/api/master-bank/confirm-merge", methods=["POST"])
def api_master_bank_confirm_merge():
    payload = request.get_json(silent=True) or {}
    approved_diff = payload.get("diff")
    if not isinstance(approved_diff, dict):
        return jsonify({"ok": False, "error": "Expected JSON body with 'diff' object."}), 400
    try:
        current_master = _resolve_request_master_data(payload)
        backup_ts = _utc_now()
        backup_name = "browser-localStorage"

        if not config.HOSTED_MODE:
            backup_path = config.DATA_DIR / "master_data_backup.json"
            backup_path.write_text(
                json.dumps({"_backup_timestamp": backup_ts, "data": current_master}, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            backup_name = backup_path.name

        merged, added = ai_tailor.deep_merge_master_diff(current_master, approved_diff)
        _save_master_data(merged)
        return jsonify(
            {
                "ok": True,
                "message": "Approved items merged.",
                "backup_file": backup_name,
                "backup_timestamp": backup_ts,
                "added": added,
                "data": merged,
            }
        )
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Merge failed: {exc}"}), 500


@app.route("/api/scrape", methods=["POST"])
def api_scrape():
    payload = request.get_json(silent=True) or {}
    company_url = (payload.get("company_url") or "").strip()
    result = scraper.fetch_company_context(company_url)
    code = 200 if result["ok"] else 400
    return jsonify(result), code


@app.route("/api/tailor", methods=["POST"])
def api_tailor():
    ai_auth, err_resp = _resolve_ai_auth()
    if err_resp:
        return err_resp

    payload = request.get_json(silent=True) or {}
    company_url = (payload.get("company_url") or "").strip()
    target_role = (payload.get("target_role") or "").strip()
    extra_context = (payload.get("extra_context") or "").strip()
    recruiter_name = (payload.get("recruiter_name") or "").strip()
    recruiter_email = (payload.get("recruiter_email") or "").strip()
    recruiter_linkedin = (payload.get("recruiter_linkedin") or "").strip()
    linkedin_hook = (payload.get("linkedin_hook") or "").strip()
    compact = bool(payload.get("compact", False))
    skip_scrape = bool(payload.get("skip_scrape", False))

    if not company_url and not extra_context:
        return jsonify(
            {"ok": False, "error": "Provide a Company URL or paste a job description / context."}
        ), 400

    try:
        master_data = _resolve_request_master_data(payload)
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Invalid master_data: {exc}"}), 400

    scraped = {
        "ok": False,
        "url": company_url,
        "title": "",
        "content": "",
        "char_count": 0,
        "truncated": False,
        "error": None,
    }
    if company_url and not skip_scrape:
        scraped = scraper.fetch_company_context(company_url)
        if not scraped["ok"] and not extra_context:
            return jsonify(
                {
                    "ok": False,
                    "error": (
                        f"Could not scrape {company_url}: {scraped['error']} "
                        "You can paste company context or a job description in the box below and try again."
                    ),
                    "scrape": scraped,
                }
            ), 502

    company_context = scraped["content"] if scraped["ok"] else ""
    if not company_context and extra_context:
        company_context = extra_context

    run_id = None
    out_dir = None
    if config.HOSTED_MODE:
        run_id, out_dir = _get_hosted_output_dir()

    try:
        with ai_tailor.use_ai_context(**ai_auth):
            agent_result = ai_tailor.run_ats_agent(
                master_data=master_data,
                company_url=scraped.get("url") or company_url,
                company_context=company_context,
                target_role=target_role,
                extra_context=extra_context,
                recruiter_name=recruiter_name,
                linkedin_hook=linkedin_hook,
                compact=compact,
                output_dir=out_dir,
            )
    except ai_tailor.BetaRateLimitError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 429
    except Exception as exc:
        return jsonify({"ok": False, "error": f"ATS Resume Agent failed: {exc}"}), 502

    tailored = agent_result["tailored"]
    resume_result = agent_result["resume"]
    ats = agent_result["ats"]
    strategist = agent_result["strategist"]
    ats_bundle = {
        **ats,
        "recommended_angle": strategist.get("recommended_angle", ""),
        "outreach_hook": strategist.get("outreach_hook", ""),
        "agent_trace": agent_result.get("agent_trace", []),
        "trace_summary": agent_result.get("trace_summary", ""),
        "retry_count": agent_result.get("retry_count", 0),
        "hallucination_report": agent_result.get("hallucination_report", {}),
        "models_used": agent_result.get("models_used", []),
    }

    now = _utc_now()
    app_data = {
        "company_name": tailored.get("company_name", "Target Company"),
        "company_url": scraped.get("url") or company_url,
        "target_role": target_role or tailored.get("role_focus", ""),
        "recruiter_name": recruiter_name,
        "recruiter_email": recruiter_email,
        "recruiter_linkedin": recruiter_linkedin,
        "company_summary": tailored.get("company_summary", "") or strategist.get("company_summary", ""),
        "scraped_excerpt": (scraped.get("content") or extra_context)[:1500],
        "tailored_json": tailored,
        "selected_projects": tailored.get("selected_project_ids", []),
        "tex_filename": resume_result["tex_filename"],
        "pdf_filename": resume_result.get("pdf_filename") or "",
        "page_count": resume_result.get("page_count"),
        "one_page_valid": resume_result.get("one_page_valid", False),
        "ats_score_pct": ats.get("ats_score_pct"),
        "ats_json": ats_bundle,
        "email_subject": tailored.get("cold_email_subject", ""),
        "email_body": tailored.get("cold_email_body", ""),
        "linkedin_dm": tailored.get("linkedin_dm", ""),
        "gmail_draft_id": "",
        "status": "drafted",
        "notes": "",
    }

    if config.HOSTED_MODE:
        record = {
            **app_data,
            "id": run_id,
            "run_id": run_id,
            "created_at": now,
            "updated_at": now,
        }
    else:
        record = db.create_application(app_data)

    tex_url, pdf_url = _artifact_urls(
        resume_result["tex_filename"],
        resume_result.get("pdf_filename"),
        run_id=run_id,
    )

    return jsonify(
        {
            "ok": True,
            "hosted_mode": config.HOSTED_MODE,
            "run_id": run_id,
            "application": record,
            "ats": ats_bundle,
            "strategist": strategist,
            "scrape": {
                "ok": scraped["ok"],
                "url": scraped.get("url"),
                "title": scraped.get("title"),
                "char_count": scraped.get("char_count", 0),
                "truncated": scraped.get("truncated", False),
                "error": scraped.get("error"),
            },
            "resume": {
                "tex_filename": resume_result["tex_filename"],
                "pdf_filename": resume_result.get("pdf_filename"),
                "tex_url": tex_url,
                "pdf_url": pdf_url,
                "compiled": resume_result["compiled"],
                "compiler_available": resume_result["compiler_available"],
                "page_count": resume_result.get("page_count"),
                "one_page_valid": resume_result.get("one_page_valid", False),
                "compact_used": resume_result.get("compact_used", False),
                "error": resume_result.get("error"),
                "tex_source": resume_result.get("tex_source", ""),
            },
        }
    )


@app.route("/api/tailor/refine", methods=["POST"])
def api_tailor_refine():
    ai_auth, err_resp = _resolve_ai_auth()
    if err_resp:
        return err_resp

    payload = request.get_json(silent=True) or {}
    user_instruction = (payload.get("user_instruction") or "").strip()
    current_tailored = payload.get("current_tailored_json")
    template_name = (payload.get("template_name") or config.RESUME_TEMPLATE_NAME).strip()
    use_brand_color = bool(payload.get("use_brand_color", True))
    compact = bool(payload.get("compact", False))
    app_id = payload.get("app_id")
    run_id = payload.get("run_id")

    if not user_instruction:
        return jsonify({"ok": False, "error": "Enter a tweak instruction first."}), 400

    record = None
    if not config.HOSTED_MODE and app_id is not None:
        try:
            record = db.get_application(int(app_id))
        except (TypeError, ValueError):
            record = None
        if not current_tailored and record:
            current_tailored = record.get("tailored_json")

    if not isinstance(current_tailored, dict) or not current_tailored:
        return jsonify({"ok": False, "error": "Missing 'current_tailored_json'."}), 400

    safe_tpl = Path(template_name).name
    if not safe_tpl.endswith(".tex") or not (config.TEMPLATES_DIR / safe_tpl).is_file():
        safe_tpl = config.RESUME_TEMPLATE_NAME

    try:
        master_data = _resolve_request_master_data(payload)
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Invalid master_data: {exc}"}), 400

    existing_ats = payload.get("ats_json") or (record.get("ats_json") if record else None) or {}
    ats_keywords = payload.get("ats_keywords") or existing_ats.get("ats_keywords") or []

    try:
        with ai_tailor.use_ai_context(**ai_auth):
            refined = ai_tailor.refine_tailored_package(
                current_tailored=current_tailored,
                user_instruction=user_instruction,
                master_data=master_data,
                ats_keywords=ats_keywords,
                compact=compact,
                use_brand_color=use_brand_color,
            )
    except ai_tailor.BetaRateLimitError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 429
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Tweak with AI failed: {exc}"}), 502

    tailored = refined["tailored"]
    out_dir = config.OUTPUT_DIR
    if config.HOSTED_MODE:
        run_id, out_dir = _get_hosted_output_dir(run_id or (str(app_id) if app_id else None))

    stem = Path(record["tex_filename"]).stem if (record and record.get("tex_filename")) else None
    if not stem:
        slug_raw = (tailored.get("company_name") or "resume").lower()
        stem = "".join(ch if ch.isalnum() else "_" for ch in slug_raw).strip("_")[:28] or "resume"

    ctx = resume_builder.build_resume_context(master_data, tailored, compact=compact)
    env = resume_builder._create_jinja_env()
    tex_source = env.get_template(safe_tpl).render(**ctx)
    compile_res = resume_builder.recompile_raw_tex(tex_source, stem, out_dir)

    used_compact = compact
    if compile_res["compiled"] and (compile_res.get("page_count") or 0) > 1 and not compact:
        used_compact = True
        ctx_c = resume_builder.build_resume_context(master_data, tailored, compact=True)
        tex_source_c = env.get_template(safe_tpl).render(**ctx_c)
        compile_res_c = resume_builder.recompile_raw_tex(tex_source_c, stem, out_dir)
        if compile_res_c["compiled"]:
            tex_source = tex_source_c
            compile_res = compile_res_c

    if not compile_res["ok"]:
        return jsonify(
            {
                "ok": False,
                "error": compile_res["error"],
                "compiler_available": compile_res["compiler_available"],
                "tailored": tailored,
                "tex_source": tex_source,
            }
        ), 400

    ats_out = None
    if refined["ats"]:
        prev_trace = list(existing_ats.get("agent_trace") or [])
        prev_trace.append(
            f"Tweak with AI: \"{user_instruction[:60]}\" ({compile_res['page_count']}p, ATS {refined['ats']['ats_score_pct']}%)"
        )
        ats_out = {
            **existing_ats,
            **refined["ats"],
            "agent_trace": prev_trace,
            "trace_summary": (existing_ats.get("trace_summary") or "Strategist -> Writer") + " -> AI Tweak",
            "hallucination_report": refined["hallucination_report"],
        }

    updated_record = None
    if not config.HOSTED_MODE and record:
        updates = {
            "company_name": tailored.get("company_name") or record.get("company_name"),
            "target_role": tailored.get("role_focus") or record.get("target_role"),
            "tailored_json": tailored,
            "selected_projects": tailored.get("selected_project_ids", []),
            "tex_filename": compile_res["tex_filename"],
            "pdf_filename": compile_res["pdf_filename"],
            "page_count": compile_res["page_count"],
            "one_page_valid": compile_res["one_page_valid"],
            "email_subject": tailored.get("cold_email_subject") or record.get("email_subject"),
            "email_body": tailored.get("cold_email_body") or record.get("email_body"),
            "linkedin_dm": tailored.get("linkedin_dm") or record.get("linkedin_dm"),
        }
        if ats_out:
            updates["ats_score_pct"] = ats_out["ats_score_pct"]
            updates["ats_json"] = ats_out
        updated_record = db.update_application(record["id"], updates)

    tex_url, pdf_url = _artifact_urls(
        compile_res["tex_filename"],
        compile_res["pdf_filename"],
        run_id=run_id if config.HOSTED_MODE else None,
    )

    return jsonify(
        {
            "ok": True,
            "run_id": run_id if config.HOSTED_MODE else None,
            "tailored": tailored,
            "tex_source": tex_source,
            "tex_filename": compile_res["tex_filename"],
            "pdf_filename": compile_res["pdf_filename"],
            "tex_url": tex_url,
            "pdf_url": pdf_url,
            "page_count": compile_res["page_count"],
            "one_page_valid": compile_res["one_page_valid"],
            "compact_used": used_compact,
            "ats": ats_out,
            "hallucination_report": refined["hallucination_report"],
            "model_used": refined["model_used"],
            "application": updated_record,
        }
    )


@app.route("/api/resume/recompile", methods=["POST"])
def api_resume_recompile():
    payload = request.get_json(silent=True) or {}
    raw_tex = payload.get("raw_tex") or ""
    company_slug = (payload.get("company_slug") or "resume").strip()
    app_id = payload.get("app_id")
    run_id = payload.get("run_id")

    out_dir = config.OUTPUT_DIR
    if config.HOSTED_MODE:
        run_id, out_dir = _get_hosted_output_dir(run_id or (str(app_id) if app_id else None))

    res = resume_builder.recompile_raw_tex(raw_tex, company_slug, out_dir)
    if not res["ok"]:
        return jsonify(
            {
                "ok": False,
                "error": res["error"],
                "compiler_available": res["compiler_available"],
                "page_count": None,
                "one_page_valid": False,
            }
        ), 400

    updated_record = None
    if not config.HOSTED_MODE and app_id is not None:
        try:
            if db.get_application(int(app_id)):
                updated_record = db.update_application(
                    int(app_id),
                    {
                        "tex_filename": res["tex_filename"],
                        "pdf_filename": res["pdf_filename"],
                        "page_count": res["page_count"],
                        "one_page_valid": res["one_page_valid"],
                    },
                )
        except (TypeError, ValueError):
            updated_record = None

    tex_url, pdf_url = _artifact_urls(
        res["tex_filename"],
        res["pdf_filename"],
        run_id=run_id if config.HOSTED_MODE else None,
    )

    return jsonify(
        {
            "ok": True,
            "run_id": run_id if config.HOSTED_MODE else None,
            "tex_source": res["tex_source"],
            "tex_filename": res["tex_filename"],
            "pdf_filename": res["pdf_filename"],
            "tex_url": tex_url,
            "pdf_url": pdf_url,
            "page_count": res["page_count"],
            "one_page_valid": res["one_page_valid"],
            "application": updated_record,
        }
    )


@app.route("/api/applications", methods=["GET"])
def api_list_applications():
    if config.HOSTED_MODE:
        return jsonify({"ok": True, "applications": [], "stats": {"total": 0, "by_status": {s: 0 for s in db.ALLOWED_STATUSES}}})
    status_filter = request.args.get("status", "").strip() or None
    search = request.args.get("q", "").strip() or None
    items = db.list_applications(status_filter=status_filter, search=search)
    return jsonify({"ok": True, "applications": items, "stats": db.get_stats()})


@app.route("/api/applications/<int:app_id>", methods=["GET"])
def api_get_application(app_id: int):
    if config.HOSTED_MODE:
        return jsonify({"ok": False, "error": "Application history is stored locally in your browser in Hosted Beta Mode."}), 404
    record = db.get_application(app_id)
    if not record:
        return jsonify({"ok": False, "error": "Application not found."}), 404

    tex_source = ""
    if record.get("tex_filename"):
        tex_path = (config.OUTPUT_DIR / record["tex_filename"]).resolve()
        if tex_path.is_file() and config.OUTPUT_DIR.resolve() in tex_path.parents:
            tex_source = tex_path.read_text(encoding="utf-8", errors="replace")

    return jsonify(
        {
            "ok": True,
            "application": record,
            "tex_url": f"/output/{record['tex_filename']}" if record.get("tex_filename") else None,
            "pdf_url": f"/output/{record['pdf_filename']}" if record.get("pdf_filename") else None,
            "tex_source": tex_source,
        }
    )


@app.route("/api/applications/<int:app_id>", methods=["PATCH"])
def api_update_application(app_id: int):
    if config.HOSTED_MODE:
        return jsonify({"ok": True, "hosted_mode": True})
    payload = request.get_json(silent=True) or {}
    if not db.get_application(app_id):
        return jsonify({"ok": False, "error": "Application not found."}), 404
    try:
        updated = db.update_application(app_id, payload)
        return jsonify({"ok": True, "application": updated, "stats": db.get_stats()})
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.route("/api/applications/<int:app_id>", methods=["DELETE"])
def api_delete_application(app_id: int):
    if config.HOSTED_MODE:
        return jsonify({"ok": True, "hosted_mode": True})
    deleted = db.delete_application(app_id)
    if not deleted:
        return jsonify({"ok": False, "error": "Application not found."}), 404
    return jsonify({"ok": True, "stats": db.get_stats()})


@app.route("/api/applications/<int:app_id>/recompile", methods=["POST"])
def api_recompile_application(app_id: int):
    if config.HOSTED_MODE:
        return jsonify({"ok": False, "error": "Use /api/resume/recompile in Hosted Beta Mode."}), 403
    record = db.get_application(app_id)
    if not record:
        return jsonify({"ok": False, "error": "Application not found."}), 404

    payload = request.get_json(silent=True) or {}
    compact = bool(payload.get("compact", False))
    try:
        master_data = _load_master_data()
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500

    tailored = record.get("tailored_json") or {}
    stem = Path(record["tex_filename"]).stem if record.get("tex_filename") else None

    resume_result = resume_builder.generate_resume(
        master_data=master_data,
        tailored=tailored,
        company_name=record.get("company_name", ""),
        target_role=record.get("target_role", ""),
        compact=compact,
        auto_compact_retry=False,
        stem_override=stem,
    )

    updated = db.update_application(
        app_id,
        {
            "tex_filename": resume_result["tex_filename"],
            "pdf_filename": resume_result.get("pdf_filename") or "",
            "page_count": resume_result.get("page_count"),
            "one_page_valid": resume_result.get("one_page_valid", False),
        },
    )

    return jsonify(
        {
            "ok": True,
            "application": updated,
            "resume": {
                "tex_filename": resume_result["tex_filename"],
                "pdf_filename": resume_result.get("pdf_filename"),
                "tex_url": f"/output/{resume_result['tex_filename']}",
                "pdf_url": (
                    f"/output/{resume_result['pdf_filename']}"
                    if resume_result.get("pdf_filename")
                    else None
                ),
                "compiled": resume_result["compiled"],
                "compiler_available": resume_result["compiler_available"],
                "page_count": resume_result.get("page_count"),
                "one_page_valid": resume_result.get("one_page_valid", False),
                "compact_used": resume_result.get("compact_used", False),
                "error": resume_result.get("error"),
                "tex_source": resume_result.get("tex_source", ""),
            },
        }
    )


@app.route("/api/applications/<int:app_id>/gmail-draft", methods=["POST"])
def api_create_gmail_draft(app_id: int):
    if config.HOSTED_MODE:
        return jsonify({"ok": False, "error": "Gmail Drafts are disabled in Hosted Beta Mode."}), 403
    record = db.get_application(app_id)
    if not record:
        return jsonify({"ok": False, "error": "Application not found."}), 404

    payload = request.get_json(silent=True) or {}
    to_email = (payload.get("recruiter_email") or record.get("recruiter_email") or "").strip()
    subject = (payload.get("email_subject") or record.get("email_subject") or "").strip()
    body = (payload.get("email_body") or record.get("email_body") or "").strip()

    attachment_path = None
    if record.get("pdf_filename"):
        candidate = (config.OUTPUT_DIR / record["pdf_filename"]).resolve()
        if candidate.is_file() and config.OUTPUT_DIR.resolve() in candidate.parents:
            attachment_path = candidate

    result = gmail_service.create_draft(
        to_email=to_email,
        subject=subject,
        body=body,
        attachment_path=attachment_path,
    )

    if not result["ok"]:
        return jsonify(result), 400

    next_status = record["status"]
    if next_status == "drafted":
        next_status = "gmail_draft"

    updated = db.update_application(
        app_id,
        {
            "recruiter_email": to_email,
            "email_subject": subject,
            "email_body": body,
            "gmail_draft_id": result.get("draft_id") or "",
            "status": next_status,
        },
    )

    return jsonify(
        {
            "ok": True,
            "draft_id": result["draft_id"],
            "draft_url": result["draft_url"],
            "attached_file": result.get("attached_file"),
            "application": updated,
            "stats": db.get_stats(),
        }
    )


@app.route("/api/gmail/connect", methods=["POST"])
def api_gmail_connect():
    if config.HOSTED_MODE:
        return jsonify({"ok": False, "error": "Gmail OAuth is disabled in Hosted Beta Mode."}), 403
    result = gmail_service.authorize_gmail()
    code = 200 if result["ok"] else 400
    return jsonify({**result, "gmail": gmail_service.get_gmail_status()}), code


@app.route("/api/stats", methods=["GET"])
def api_stats():
    if config.HOSTED_MODE:
        return jsonify({"ok": True, "stats": {"total": 0, "by_status": {s: 0 for s in db.ALLOWED_STATUSES}}})
    return jsonify({"ok": True, "stats": db.get_stats()})


@app.route("/output/<path:filename>", methods=["GET"])
def serve_output_file(filename: str):
    if config.HOSTED_MODE:
        return jsonify({"ok": False, "error": "Not available in Hosted Beta Mode."}), 404
    safe_dir = config.OUTPUT_DIR.resolve()
    target = (safe_dir / filename).resolve()
    if safe_dir not in target.parents or not target.is_file():
        return jsonify({"ok": False, "error": "File not found."}), 404
    return send_from_directory(str(safe_dir), target.name, as_attachment=False)


@app.route("/hosted-output/<run_id>/<path:filename>", methods=["GET"])
def serve_hosted_output_file(run_id: str, filename: str):
    if not _UUID_RE.match((run_id or "").strip().lower()):
        return jsonify({"ok": False, "error": "Invalid artifact id."}), 404
    root = config.HOSTED_OUTPUT_ROOT.resolve()
    run_dir = (root / run_id.lower()).resolve()
    target = (run_dir / filename).resolve()
    if root not in run_dir.parents or run_dir not in target.parents or not target.is_file():
        return jsonify({"ok": False, "error": "File not found."}), 404
    return send_from_directory(str(run_dir), target.name, as_attachment=False)


if __name__ == "__main__":
    port = 7860 if config.HOSTED_MODE else config.FLASK_PORT
    host = "0.0.0.0" if config.HOSTED_MODE else "127.0.0.1"
    app.run(host=host, port=port, debug=(False if config.HOSTED_MODE else config.FLASK_DEBUG))
