"""Smart Magic Import: parse unstructured career text into master_data.json entries."""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import re
from typing import List, Tuple

from pydantic import BaseModel, Field

from services import ai_tailor

MAX_IMPORT_FILES = 5
MAX_IMPORT_TOTAL_BYTES = 10 * 1024 * 1024  # 10 MB total
ALLOWED_IMPORT_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


class ParsedProject(BaseModel):
    id: str = Field(default="", description="Short slug starting with proj_ (e.g. proj_smart_traffic)")
    name: str = Field(..., description="Exact project name from the input text")
    tagline: str = Field(default="", description="Short 1-line summary only if supported by the text")
    url: str = Field(default="", description="Repository or demo URL ONLY if explicitly present in the text")
    date: str = Field(default="", description="Date/year ONLY if explicitly present in the text")
    tech_stack: List[str] = Field(default_factory=list, description="Technologies explicitly mentioned for this project")
    keywords: List[str] = Field(default_factory=list, description="Short domain keywords derived strictly from the text")
    bullets: List[str] = Field(default_factory=list, description="Concise factual bullets preserving exact metrics from the text")


class ParsedExperience(BaseModel):
    title: str = Field(..., description="Role or internship title from the input text")
    company: str = Field(..., description="Company, lab, or institute name from the input text")
    dates: str = Field(default="", description="Dates ONLY if explicitly present in the text")
    location: str = Field(default="", description="Location ONLY if explicitly present in the text")
    technologies: List[str] = Field(default_factory=list, description="Tools/technologies explicitly mentioned")
    bullets: List[str] = Field(default_factory=list, description="Concise factual bullets preserving exact metrics from the text")


class ParsedSkillGroup(BaseModel):
    category: str = Field(..., description="Skill category name (reuse existing category names when they fit)")
    items: List[str] = Field(default_factory=list, description="Explicitly mentioned skills/tools only")


class ParsedImport(BaseModel):
    projects: List[ParsedProject] = Field(default_factory=list)
    experience: List[ParsedExperience] = Field(default_factory=list)
    skills: List[ParsedSkillGroup] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)
    leadership: List[str] = Field(default_factory=list)
    notes: List[str] = Field(
        default_factory=list,
        description="Optional short notes (e.g. missing details the user might add later)",
    )


IMPORTER_INSTRUCTION = """You extract structured resume facts from messy, unstructured user text.
STRICT ZERO-HALLUCINATION RULES:
1. Extract ONLY facts explicitly present in raw_text.
2. NEVER invent metrics, percentages, dates, URLs, locations, companies, or skills not stated in raw_text.
3. If a field (url, date, location, tagline, etc.) is NOT present in raw_text, leave it as "" or [].
4. For projects, assign an id formatted as "proj_<lowercase_slug>".
5. Reuse existing skill category names (from existing_categories) whenever a skill fits cleanly.
6. Put ONLY new items clearly described in raw_text. Keep strings plain text (no markdown, no leading bullet symbols).
7. Preserve every exact number, metric, and tool name mentioned in raw_text.
"""


def _clean_text(value: str) -> str:
    text = (value or "").strip()
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"__(.+?)__", r"\1", text)
    text = re.sub(r"^[\-\*\•]\s+", "", text)
    return text.strip()


def _norm(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip().lower())


def _slugify_project_id(raw_id: str, name: str, used_ids: set[str]) -> str:
    base_src = raw_id.strip() if raw_id and raw_id.strip() else name
    base_src = re.sub(r"^proj[_\- ]*", "", base_src.lower())
    slug = re.sub(r"[^a-z0-9]+", "_", base_src).strip("_")[:28].strip("_") or "project"
    candidate = f"proj_{slug}"
    counter = 2
    while candidate in used_ids:
        candidate = f"proj_{slug}_{counter}"
        counter += 1
    used_ids.add(candidate)
    return candidate


def _sanitize_parsed(raw: dict, raw_text: str, existing_data: dict) -> dict:
    """Clean parsed output and double-check URLs actually appear in raw_text."""
    existing_ids = {p.get("id", "") for p in existing_data.get("projects", []) if p.get("id")}
    used_ids = set(existing_ids)
    raw_lower = (raw_text or "").lower()

    projects = []
    for p in raw.get("projects", []):
        name = _clean_text(p.get("name", ""))
        if not name:
            continue
        url = (p.get("url") or "").strip()
        # Extra anti-hallucination guard: keep URL only if its core string appears in input text
        if url and not (
            re.match(r"^https?://", url, flags=re.IGNORECASE)
            and re.sub(r"^https?://(www\.)?", "", url.lower()).rstrip("/") in raw_lower
        ):
            url = ""
        tech = [_clean_text(t) for t in p.get("tech_stack", []) if _clean_text(t)]
        bullets = [_clean_text(b) for b in p.get("bullets", []) if _clean_text(b)]
        keywords = [_clean_text(k) for k in p.get("keywords", []) if _clean_text(k)]
        pid = _slugify_project_id(p.get("id", ""), name, used_ids)
        projects.append(
            {
                "id": pid,
                "name": name,
                "tagline": _clean_text(p.get("tagline", "")),
                "url": url,
                "date": _clean_text(p.get("date", "")),
                "tech_stack": tech,
                "keywords": keywords,
                "bullets": bullets,
            }
        )

    experience = []
    for e in raw.get("experience", []):
        title = _clean_text(e.get("title", ""))
        company = _clean_text(e.get("company", ""))
        if not title and not company:
            continue
        experience.append(
            {
                "title": title,
                "company": company,
                "dates": _clean_text(e.get("dates", "")),
                "location": _clean_text(e.get("location", "")),
                "technologies": [_clean_text(t) for t in e.get("technologies", []) if _clean_text(t)],
                "bullets": [_clean_text(b) for b in e.get("bullets", []) if _clean_text(b)],
            }
        )

    skills = []
    seen_skill_global: set[str] = set()
    for grp in raw.get("skills", []):
        cat = _clean_text(grp.get("category", "")) or "Other"
        items = []
        for s in grp.get("items", []):
            sc = _clean_text(s)
            sn = _norm(sc)
            if sc and sn not in seen_skill_global:
                items.append(sc)
                seen_skill_global.add(sn)
        if items:
            skills.append({"category": cat, "items": items})

    def _clean_list(key: str) -> List[str]:
        out: List[str] = []
        seen: set[str] = set()
        for item in raw.get(key, []):
            c = _clean_text(str(item))
            n = _norm(c)
            if c and n not in seen:
                out.append(c)
                seen.add(n)
        return out

    certifications = _clean_list("certifications")
    achievements = _clean_list("achievements")
    leadership = _clean_list("leadership")
    notes = _clean_list("notes")

    total_skills = sum(len(g["items"]) for g in skills)
    return {
        "projects": projects,
        "experience": experience,
        "skills": skills,
        "certifications": certifications,
        "achievements": achievements,
        "leadership": leadership,
        "notes": notes,
        "summary_counts": {
            "projects": len(projects),
            "experience": len(experience),
            "skills": total_skills,
            "certifications": len(certifications),
            "achievements": len(achievements),
            "leadership": len(leadership),
        },
    }


def extract_text_from_file(filename: str, raw_bytes: bytes) -> str:
    """Extract readable plain text from a single .pdf, .docx, .txt, or .md file."""
    clean_name = (filename or "").strip()
    ext = Path(clean_name).suffix.lower()
    if ext not in ALLOWED_IMPORT_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type for '{clean_name}'. Allowed: .pdf, .docx, .txt, .md."
        )
    if not raw_bytes:
        raise ValueError(f"File '{clean_name}' is empty.")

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
        raise ValueError(f"No readable text could be extracted from '{clean_name}'.")
    return text


class ImportSizeLimitError(ValueError):
    """Raised when uploaded files exceed the total size limit."""


def combine_extracted_files(files: List[Tuple[str, bytes]]) -> Tuple[str, List[dict]]:
    """Validate count/size/types, extract text from each file, and concatenate with SOURCE headers."""
    valid_files = [(name, data) for name, data in files if (name or "").strip()]
    if not valid_files:
        raise ValueError("Please attach at least one file (.pdf, .docx, .txt, or .md).")
    if len(valid_files) > MAX_IMPORT_FILES:
        raise ValueError(f"Too many files ({len(valid_files)}). Maximum is {MAX_IMPORT_FILES} files per import.")

    total_bytes = sum(len(data or b"") for _, data in valid_files)
    if total_bytes > MAX_IMPORT_TOTAL_BYTES:
        raise ImportSizeLimitError(
            f"Combined file size ({total_bytes / (1024 * 1024):.1f} MB) exceeds the 10 MB limit."
        )

    sections: List[str] = []
    meta: List[dict] = []
    for name, raw_bytes in valid_files:
        safe_name = Path(name).name
        extracted = extract_text_from_file(safe_name, raw_bytes)
        sections.append(f"--- SOURCE: {safe_name} ---\n{extracted}")
        meta.append({
            "filename": safe_name,
            "size_bytes": len(raw_bytes),
            "char_count": len(extracted),
        })

    combined = "\n\n".join(sections)
    return combined, meta


def parse_unstructured_input(raw_text: str, existing_data: dict) -> dict:
    """Use Gemini structured output to extract new master_data entries without saving."""
    cleaned_input = (raw_text or "").strip()
    if len(cleaned_input) < 10:
        raise ValueError("Please paste at least a short sentence describing your project, experience, or skills.")

    existing_categories = list((existing_data.get("skills") or {}).keys())
    existing_project_names = [p.get("name", "") for p in existing_data.get("projects", []) if p.get("name")]

    prompt = f"""Parse the unstructured text below into structured additions for the user's master resume bank.

EXISTING SKILL CATEGORIES (reuse these names where appropriate):
{json.dumps(existing_categories)}

EXISTING PROJECT NAMES (for context — avoid duplicating unless the user clearly pasted new info):
{json.dumps(existing_project_names)}

UNSTRUCTURED INPUT TEXT:
\"\"\"
{cleaned_input[:32000]}
\"\"\"

Remember:
- Extract ONLY facts explicitly present in the input text.
- Never fabricate URLs, dates, metrics, or tools.
- Put only sections that actually appear in the text; leave all other arrays empty.
"""
    raw_parsed, model_used = ai_tailor._call_gemini_structured(
        prompt=prompt,
        schema=ParsedImport,
        system_instruction=IMPORTER_INSTRUCTION,
        temperature=0.1,
    )
    result = _sanitize_parsed(raw_parsed, cleaned_input, existing_data)
    result["model_used"] = model_used
    return result


def _leadership_string_to_dict(entry: str) -> dict:
    text = _clean_text(entry)
    for sep in (" - ", " -- ", " — ", ": "):
        if sep in text:
            head, tail = text.split(sep, 1)
            return {"title": head.strip(), "organization": "", "description": tail.strip()}
    return {"title": text, "organization": "", "description": ""}


def merge_into_master(existing_data: dict, extracted: dict) -> Tuple[dict, dict]:
    """Safely merge extracted items into master_data.json without deleting existing entries."""
    merged = copy.deepcopy(existing_data)
    summary = {
        "added": {
            "projects": 0,
            "experience": 0,
            "skills": 0,
            "certifications": 0,
            "achievements": 0,
            "leadership": 0,
        },
        "skipped_duplicates": {
            "projects": 0,
            "experience": 0,
            "skills": 0,
            "certifications": 0,
            "achievements": 0,
            "leadership": 0,
        },
    }

    # --- Projects ---
    projects = merged.setdefault("projects", [])
    existing_proj_ids = {p.get("id", "") for p in projects if p.get("id")}
    existing_proj_names = {_norm(p.get("name", "")) for p in projects if p.get("name")}
    used_ids = set(existing_proj_ids)

    for p in extracted.get("projects", []):
        name = _clean_text(p.get("name", ""))
        if not name:
            continue
        if _norm(name) in existing_proj_names:
            summary["skipped_duplicates"]["projects"] += 1
            continue
        pid = _slugify_project_id(p.get("id", ""), name, used_ids)
        projects.append(
            {
                "id": pid,
                "name": name,
                "tagline": _clean_text(p.get("tagline", "")),
                "tech_stack": [_clean_text(t) for t in p.get("tech_stack", []) if _clean_text(t)],
                "url": (p.get("url") or "").strip(),
                "date": _clean_text(p.get("date", "")),
                "keywords": [_clean_text(k) for k in p.get("keywords", []) if _clean_text(k)],
                "bullets": [_clean_text(b) for b in p.get("bullets", []) if _clean_text(b)],
            }
        )
        existing_proj_names.add(_norm(name))
        summary["added"]["projects"] += 1

    # --- Experience (maps title -> role to match master_data.json) ---
    experience = merged.setdefault("experience", [])
    existing_exp_keys = {
        (_norm(e.get("company", "")), _norm(e.get("role", "")), _norm(e.get("dates", "")))
        for e in experience
    }
    for e in extracted.get("experience", []):
        role = _clean_text(e.get("title") or e.get("role") or "")
        company = _clean_text(e.get("company", ""))
        dates = _clean_text(e.get("dates", ""))
        if not role and not company:
            continue
        key = (_norm(company), _norm(role), _norm(dates))
        if key in existing_exp_keys:
            summary["skipped_duplicates"]["experience"] += 1
            continue
        experience.append(
            {
                "company": company,
                "role": role,
                "dates": dates,
                "location": _clean_text(e.get("location", "")),
                "technologies": [_clean_text(t) for t in e.get("technologies", []) if _clean_text(t)],
                "bullets": [_clean_text(b) for b in e.get("bullets", []) if _clean_text(b)],
            }
        )
        existing_exp_keys.add(key)
        summary["added"]["experience"] += 1

    # --- Skills (case-insensitive dedup across ALL categories) ---
    skills_dict = merged.setdefault("skills", {})
    existing_cat_map = {_norm(cat): cat for cat in skills_dict.keys()}
    global_skills = {
        _norm(s) for items in skills_dict.values() if isinstance(items, list) for s in items
    }
    for grp in extracted.get("skills", []):
        raw_cat = _clean_text(grp.get("category", "")) or "Other"
        target_cat = existing_cat_map.get(_norm(raw_cat), raw_cat)
        cat_list = skills_dict.setdefault(target_cat, [])
        existing_cat_map[_norm(target_cat)] = target_cat
        for s in grp.get("items", []):
            sc = _clean_text(s)
            sn = _norm(sc)
            if not sc:
                continue
            if sn in global_skills:
                summary["skipped_duplicates"]["skills"] += 1
                continue
            cat_list.append(sc)
            global_skills.add(sn)
            summary["added"]["skills"] += 1

    # --- Certifications ---
    certs = merged.setdefault("certifications", [])
    existing_certs = {_norm(c) for c in certs}
    for c in extracted.get("certifications", []):
        cc = _clean_text(str(c))
        cn = _norm(cc)
        if not cc:
            continue
        if cn in existing_certs:
            summary["skipped_duplicates"]["certifications"] += 1
            continue
        certs.append(cc)
        existing_certs.add(cn)
        summary["added"]["certifications"] += 1

    # --- Achievements ---
    achievements = merged.setdefault("achievements", [])
    existing_ach = {_norm(a) for a in achievements}
    for a in extracted.get("achievements", []):
        ac = _clean_text(str(a))
        an = _norm(ac)
        if not ac:
            continue
        if an in existing_ach:
            summary["skipped_duplicates"]["achievements"] += 1
            continue
        achievements.append(ac)
        existing_ach.add(an)
        summary["added"]["achievements"] += 1

    # --- Leadership (accepts string or dict; stored in master_data dict shape) ---
    leadership = merged.setdefault("leadership", [])
    existing_lead = set()
    for l in leadership:
        if isinstance(l, dict):
            existing_lead.add(_norm(f"{l.get('title', '')} {l.get('organization', '')} {l.get('description', '')}"))
            if l.get("title"):
                existing_lead.add(_norm(l["title"]))
        else:
            existing_lead.add(_norm(str(l)))

    for l in extracted.get("leadership", []):
        entry = l if isinstance(l, dict) else _leadership_string_to_dict(str(l))
        title = _clean_text(entry.get("title", ""))
        if not title:
            continue
        full_norm = _norm(f"{title} {entry.get('organization', '')} {entry.get('description', '')}")
        if full_norm in existing_lead or _norm(title) in existing_lead:
            summary["skipped_duplicates"]["leadership"] += 1
            continue
        leadership.append(
            {
                "title": title,
                "organization": _clean_text(entry.get("organization", "")),
                "description": _clean_text(entry.get("description", "")),
            }
        )
        existing_lead.add(full_norm)
        existing_lead.add(_norm(title))
        summary["added"]["leadership"] += 1

    return merged, summary
