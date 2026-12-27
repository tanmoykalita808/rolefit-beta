"""Jinja2 LaTeX resume renderer, escaping utilities, Tectonic compiler, and 1-page validator."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from jinja2 import Environment, FileSystemLoader
from pypdf import PdfReader

import config

_LATEX_REPLACEMENTS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
_LATEX_ESCAPE_RE = re.compile("|".join(re.escape(k) for k in _LATEX_REPLACEMENTS.keys()))

_UNICODE_NORMALIZE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "--",
        "\u2014": "---",
        "\u2026": "...",
        "\u00a0": " ",
        "\u2022": "-",
        "\u2212": "-",
        "\u00d7": "x",
        "\u20b9": "Rs. ",
    }
)

_BOLD_MD_RE = re.compile(r"\*\*(.+?)\*\*")


def latex_escape(value: Any) -> str:
    """Safely escape plain text for LaTeX in a single pass (% -> \\%, never 'percent')."""
    if value is None:
        return ""
    text = str(value).translate(_UNICODE_NORMALIZE)
    escaped = _LATEX_ESCAPE_RE.sub(lambda m: _LATEX_REPLACEMENTS[m.group(0)], text)
    # Glue currency prefix to its number so "Rs. 65,000" never wraps across lines
    return re.sub(r"\bRs\.\s+", "Rs.~", escaped)


def latex_escape_with_bold(value: Any) -> str:
    """Escape LaTeX special characters first, THEN convert **text** to \\textbf{text}."""
    escaped = latex_escape(value)
    converted = _BOLD_MD_RE.sub(r"\\textbf{\1}", escaped)
    # Remove any stray unpaired ** markers so they never leak into the PDF
    return converted.replace("**", "")


def latex_date(value: Any) -> str:
    """Escape date strings while preserving '--' en-dash ranges."""
    return latex_escape(value)


def latex_url(value: Any) -> str:
    """Sanitize a URL for use inside \\href{...}{...}."""
    if not value:
        return ""
    url = str(value).strip()
    url = url.replace("%", r"\%").replace("#", r"\#")
    return url


def clean_url_label(value: Any) -> str:
    """Create a concise human-readable label for a URL."""
    if not value:
        return ""
    label = re.sub(r"^https?://(www\.)?", "", str(value).strip())
    return label.rstrip("/")


def latex_comma_list(items: Any) -> str:
    """Escape each item for LaTeX and join with clean comma separators."""
    if not items:
        return ""
    if isinstance(items, str):
        return latex_escape(items)
    return ", ".join(latex_escape(x) for x in items if str(x).strip())


def latex_bullet_list(items: Any) -> str:
    """Escape each item for LaTeX and join with a crisp bullet separator."""
    if not items:
        return ""
    if isinstance(items, str):
        return latex_escape(items)
    return r" \textbullet\ ".join(latex_escape(x) for x in items if str(x).strip())


def _slugify(text: str, max_len: int = 28) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return (slug[:max_len].strip("_") or "resume")


def _create_jinja_env() -> Environment:
    """Create a Jinja2 environment with LaTeX-safe delimiters."""
    env = Environment(
        loader=FileSystemLoader(str(config.TEMPLATES_DIR)),
        block_start_string="((*",
        block_end_string="*))",
        variable_start_string="(((",
        variable_end_string=")))",
        comment_start_string="((#",
        comment_end_string="#))",
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["tex"] = latex_escape
    env.filters["tex_rich"] = latex_escape_with_bold
    env.filters["tex_url"] = latex_url
    env.filters["tex_list"] = latex_bullet_list
    env.filters["tex_commas"] = latex_comma_list
    env.filters["url_label"] = clean_url_label
    return env


def _resolve_tectonic_bin() -> Optional[str]:
    """Locate tectonic binary from config, PATH, or standard local install folder."""
    configured = (config.TECTONIC_BIN or "tectonic").strip()
    found = shutil.which(configured)
    if found:
        return found
    candidate = Path(configured)
    if candidate.is_file():
        return str(candidate)
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        win_default = Path(local_app) / "Programs" / "tectonic" / "tectonic.exe"
        if win_default.is_file():
            return str(win_default)
    return None


def check_tectonic_status() -> dict:
    """Check whether tectonic CLI is installed and accessible."""
    path = _resolve_tectonic_bin()
    if not path:
        return {
            "available": False,
            "path": None,
            "version": None,
            "hint": "Download tectonic.exe from https://github.com/tectonic-typesetting/tectonic/releases and add it to PATH or set TECTONIC_BIN in .env.",
        }
    version = None
    try:
        proc = subprocess.run(
            [path, "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            version = (proc.stdout or proc.stderr).strip().splitlines()[0]
    except Exception:
        version = None
    return {"available": True, "path": path, "version": version, "hint": None}


def build_resume_context(master_data: dict, tailored: dict, compact: bool = False) -> dict:
    """Combine locked master_data with tailored AI selections for template rendering."""
    profile = dict(master_data.get("profile", {}))
    if tailored.get("headline"):
        profile["headline"] = str(tailored["headline"]).strip()
    raw_accent = str(tailored.get("brand_accent_hex") or "1E5AA8").strip().lstrip("#").upper()
    accent_hex = raw_accent if re.fullmatch(r"[0-9A-F]{6}", raw_accent) else "1E5AA8"
    education = list(master_data.get("education", []))
    leadership = list(master_data.get("leadership", []))
    achievements = list(master_data.get("achievements", []))

    # Experience: preserve locked company/role/dates/location/technologies, optionally apply tailored bullets
    exp_overrides = {
        ov["index"]: ov["selected_bullets"]
        for ov in tailored.get("experience_overrides", [])
        if isinstance(ov.get("index"), int) and ov.get("selected_bullets")
    }
    experience = []
    for idx, exp in enumerate(master_data.get("experience", [])):
        bullets = exp_overrides.get(idx) or list(exp.get("bullets", []))
        if compact:
            bullets = bullets[:3]
        raw_tech = exp.get("technologies", [])
        tech_str = ", ".join(raw_tech) if isinstance(raw_tech, list) else str(raw_tech or "")
        experience.append(
            {
                "company": exp.get("company", ""),
                "role": exp.get("role", ""),
                "dates": exp.get("dates", ""),
                "location": exp.get("location", ""),
                "technologies": tech_str,
                "bullets": bullets,
            }
        )

    # Projects: preserve locked metadata, use tailored bullets
    projects_by_id = {p["id"]: p for p in master_data.get("projects", []) if p.get("id")}
    tailored_proj_map = {
        item["id"]: item.get("tailored_bullets", [])
        for item in tailored.get("tailored_projects", [])
        if item.get("id")
    }
    max_projects = 3
    max_proj_bullets = 3

    projects = []
    for pid in tailored.get("selected_project_ids", [])[:max_projects]:
        base = projects_by_id.get(pid)
        if not base:
            continue
        bullets = tailored_proj_map.get(pid) or list(base.get("bullets", []))
        projects.append(
            {
                "id": pid,
                "name": base.get("name", ""),
                "tagline": base.get("tagline", ""),
                "tech_stack": " | ".join(base.get("tech_stack", [])),
                "url": base.get("url", ""),
                "date": base.get("date", ""),
                "bullets": bullets[:max_proj_bullets],
            }
        )

    if not projects:
        for base in master_data.get("projects", [])[:3]:
            projects.append(
                {
                    "id": base.get("id", ""),
                    "name": base.get("name", ""),
                    "tagline": base.get("tagline", ""),
                    "tech_stack": " | ".join(base.get("tech_stack", [])),
                    "url": base.get("url", ""),
                    "date": base.get("date", ""),
                    "bullets": list(base.get("bullets", []))[:max_proj_bullets],
                }
            )

    # Skills (keep as list so template joins with crisp \textbullet separators)
    skills = []
    for cat in tailored.get("skill_categories", []):
        if cat.get("category") and cat.get("items"):
            skills.append({"category": cat["category"], "items": list(cat["items"])})
    if not skills:
        for cat_name, items in master_data.get("skills", {}).items():
            if items:
                skills.append({"category": cat_name, "items": list(items)})

    summary = (tailored.get("tailored_summary") or profile.get("default_summary") or "").strip()

    # Leadership bullets (prefer tailored 1-line strings, fallback cleanly to master_data)
    leadership_raw = tailored.get("leadership") or []
    leadership_bullets: list[str] = []
    if leadership_raw and isinstance(leadership_raw, list):
        for item in leadership_raw:
            if isinstance(item, dict):
                title = str(item.get("title", "")).strip()
                org = str(item.get("organization", "")).strip()
                desc = str(item.get("description", "")).strip()
                if title:
                    head = f"**{title}**" + (f", {org}" if org else "")
                    leadership_bullets.append(f"{head} -- {desc}" if desc else head)
            elif str(item).strip():
                leadership_bullets.append(str(item).strip())
    if not leadership_bullets:
        for item in master_data.get("leadership", []):
            if isinstance(item, dict):
                title = str(item.get("title", "")).strip()
                org = str(item.get("organization", "")).strip()
                desc = str(item.get("description", "")).strip()
                if title:
                    head = f"**{title}**" + (f", {org}" if org else "")
                    leadership_bullets.append(f"{head} -- {desc}" if desc else head)
            elif str(item).strip():
                leadership_bullets.append(str(item).strip())

    # Achievement bullets (prefer tailored 1-line strings, fallback to master_data)
    ach_raw = tailored.get("achievements") or []
    achievement_bullets = [str(a).strip() for a in ach_raw if str(a).strip()]
    if not achievement_bullets:
        achievement_bullets = [str(a).strip() for a in master_data.get("achievements", []) if str(a).strip()]

    return {
        "profile": profile,
        "accent_hex": accent_hex,
        "summary": summary,
        "education": education,
        "experience": experience,
        "projects": projects,
        "skills": skills,
        "leadership": leadership,
        "leadership_bullets": leadership_bullets,
        "achievements": achievements[:3] if compact else achievements,
        "achievement_bullets": achievement_bullets,
        "compact": compact,
    }


def render_tex(context: dict, output_path: Path, template_name: Optional[str] = None) -> str:
    """Render the Jinja2 LaTeX template to a .tex file and return the rendered source."""
    env = _create_jinja_env()
    template = env.get_template(template_name or config.RESUME_TEMPLATE_NAME)
    tex_source = template.render(**context)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(tex_source, encoding="utf-8")
    return tex_source


def validate_pdf_pages(pdf_path: Path) -> dict:
    """Validate that a generated PDF exists and has exactly 1 page using pypdf."""
    if not pdf_path.exists():
        return {"page_count": None, "one_page_valid": False, "error": "PDF file not found."}
    try:
        reader = PdfReader(str(pdf_path))
        count = len(reader.pages)
        return {
            "page_count": count,
            "one_page_valid": count == 1,
            "error": None if count == 1 else f"Resume rendered to {count} pages (target: 1 page).",
        }
    except Exception as exc:
        return {"page_count": None, "one_page_valid": False, "error": f"PDF validation failed: {exc}"}


def compile_tex_to_pdf(tex_path: Path, output_dir: Optional[Path] = None) -> dict:
    """Compile a .tex file to PDF using the tectonic CLI and validate 1-page length."""
    out_dir = output_dir or config.OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{tex_path.stem}.pdf"

    tectonic_path = _resolve_tectonic_bin()
    if not tectonic_path:
        return {
            "compiled": False,
            "compiler_available": False,
            "pdf_path": None,
            "pdf_filename": None,
            "page_count": None,
            "one_page_valid": False,
            "error": "tectonic CLI not found on PATH. The .tex file was generated and can be downloaded or compiled once Tectonic is installed.",
        }

    try:
        proc = subprocess.run(
            [tectonic_path, "--outdir", str(out_dir), str(tex_path)],
            capture_output=True,
            text=True,
            timeout=config.TECTONIC_TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "compiled": False,
            "compiler_available": True,
            "pdf_path": None,
            "pdf_filename": None,
            "page_count": None,
            "one_page_valid": False,
            "error": f"Tectonic timed out after {config.TECTONIC_TIMEOUT}s.",
        }
    except Exception as exc:
        return {
            "compiled": False,
            "compiler_available": True,
            "pdf_path": None,
            "pdf_filename": None,
            "page_count": None,
            "one_page_valid": False,
            "error": f"Failed to run Tectonic: {exc}",
        }

    if proc.returncode != 0 or not pdf_path.exists():
        log = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
        tail = "\n".join(log.splitlines()[-15:]) if log else "Unknown LaTeX error."
        return {
            "compiled": False,
            "compiler_available": True,
            "pdf_path": None,
            "pdf_filename": None,
            "page_count": None,
            "one_page_valid": False,
            "error": f"Tectonic compilation failed:\n{tail}",
        }

    validation = validate_pdf_pages(pdf_path)
    return {
        "compiled": True,
        "compiler_available": True,
        "pdf_path": str(pdf_path),
        "pdf_filename": pdf_path.name,
        "page_count": validation["page_count"],
        "one_page_valid": validation["one_page_valid"],
        "error": validation["error"],
    }


def generate_resume(
    master_data: dict,
    tailored: dict,
    company_name: str = "",
    target_role: str = "",
    compact: bool = False,
    auto_compact_retry: bool = True,
    stem_override: Optional[str] = None,
    output_dir: Optional[Path] = None,
) -> dict:
    """Render .tex, compile PDF with Tectonic, and retry once in compact mode if > 1 page."""
    config.ensure_directories()
    out_dir = Path(output_dir).resolve() if output_dir else config.OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    if stem_override:
        stem = re.sub(r"[^a-zA-Z0-9_\-]", "_", stem_override).strip("_") or "resume"
    else:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        company_slug = _slugify(company_name or tailored.get("company_name", "company"), 24)
        role_slug = _slugify(target_role or tailored.get("role_focus", "role"), 18)
        stem = f"{company_slug}_{role_slug}_{ts}"

    tex_path = out_dir / f"{stem}.tex"
    used_compact = compact

    context = build_resume_context(master_data, tailored, compact=used_compact)
    tex_source = render_tex(context, tex_path)
    compile_result = compile_tex_to_pdf(tex_path, out_dir)

    # Automatic single retry in compact mode when PDF exceeds 1 page
    if (
        auto_compact_retry
        and not used_compact
        and compile_result["compiled"]
        and (compile_result["page_count"] or 0) > 1
    ):
        used_compact = True
        context = build_resume_context(master_data, tailored, compact=True)
        tex_source = render_tex(context, tex_path)
        compile_result = compile_tex_to_pdf(tex_path, out_dir)

    return {
        "stem": stem,
        "tex_path": str(tex_path),
        "tex_filename": tex_path.name,
        "tex_source": tex_source,
        "compact_used": used_compact,
        **compile_result,
    }


def recompile_raw_tex(
    raw_tex: str,
    company_slug: str = "resume",
    output_dir: Optional[Path] = None,
) -> dict:
    """Safely compile edited raw LaTeX in a temp dir so the last valid PDF stays intact on error."""
    import tempfile

    source = raw_tex or ""
    if not source.strip():
        return {
            "ok": False,
            "compiled": False,
            "compiler_available": bool(_resolve_tectonic_bin()),
            "tex_filename": None,
            "pdf_filename": None,
            "page_count": None,
            "one_page_valid": False,
            "error": "LaTeX source cannot be empty.",
        }

    out_dir = (output_dir or config.OUTPUT_DIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^a-zA-Z0-9_\-]", "_", Path(company_slug or "resume").stem).strip("_")[:64] or "resume"
    target_tex = out_dir / f"{stem}.tex"
    target_pdf = out_dir / f"{stem}.pdf"

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        tmp_tex = tmp_dir / f"{stem}.tex"
        tmp_tex.write_text(source, encoding="utf-8")
        compile_res = compile_tex_to_pdf(tmp_tex, tmp_dir)

        if not compile_res["compiled"]:
            return {
                "ok": False,
                "compiled": False,
                "compiler_available": compile_res["compiler_available"],
                "tex_filename": target_tex.name if target_tex.exists() else None,
                "pdf_filename": target_pdf.name if target_pdf.exists() else None,
                "page_count": None,
                "one_page_valid": False,
                "error": compile_res["error"],
            }

        # Atomic swap only after successful compilation so last valid PDF is never corrupted
        tmp_pdf = Path(compile_res["pdf_path"])
        target_tex.write_text(source, encoding="utf-8")
        shutil.copy2(str(tmp_pdf), str(target_pdf))

    validation = validate_pdf_pages(target_pdf)
    return {
        "ok": True,
        "compiled": True,
        "compiler_available": True,
        "stem": stem,
        "tex_path": str(target_tex),
        "tex_filename": target_tex.name,
        "pdf_path": str(target_pdf),
        "pdf_filename": target_pdf.name,
        "tex_source": source,
        "page_count": validation["page_count"],
        "one_page_valid": validation["one_page_valid"],
        "error": validation["error"],
    }
