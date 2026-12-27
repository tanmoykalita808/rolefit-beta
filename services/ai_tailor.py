"""3-step self-correcting ATS Resume Agent powered by Gemini structured JSON outputs.

Step 1: run_strategist         -> company summary, 8-10 ATS keywords, angle, outreach hook
Step 2: run_writer             -> tailored resume content + outreach drafts + accent color
Step 3: run_critic_and_compile -> hallucination check, ATS match score, 1-page PDF compile
                                  with max 2 auto-fix retries (trim or keyword boost)
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path
import re
import time
from typing import Callable, Iterator, List, Optional, Tuple

from pydantic import BaseModel, Field

import config
from services import resume_builder

MAX_CRITIC_RETRIES = 2
MIN_ATS_SCORE_FOR_BOOST = 60
DEFAULT_ACCENT_HEX = "1E5AA8"

# Thread-safe per-request Gemini API key, model & beta-key flag for Hosted Beta Mode
_REQUEST_API_KEY: ContextVar[Optional[str]] = ContextVar("rolefit_request_api_key", default=None)
_REQUEST_MODEL: ContextVar[Optional[str]] = ContextVar("rolefit_request_model", default=None)
_USING_BETA_KEY: ContextVar[bool] = ContextVar("rolefit_using_beta_key", default=False)

BETA_QUOTA_MESSAGE = (
    "Free beta quota is temporarily busy. Wait 30 seconds or add your own free Gemini API key in Settings."
)


class BetaRateLimitError(RuntimeError):
    """Raised when the shared free beta Gemini key hits a 429 rate-limit error."""


@contextmanager
def use_ai_context(
    api_key: Optional[str],
    model: Optional[str] = None,
    using_beta_key: bool = False,
) -> Iterator[None]:
    """Scope per-request Gemini credentials, model override, and beta flag safely across threads."""
    t_key = _REQUEST_API_KEY.set((api_key or "").strip() or None)
    t_model = _REQUEST_MODEL.set((model or "").strip() or None)
    t_beta = _USING_BETA_KEY.set(bool(using_beta_key))
    try:
        yield
    finally:
        _REQUEST_API_KEY.reset(t_key)
        _REQUEST_MODEL.reset(t_model)
        _USING_BETA_KEY.reset(t_beta)


@contextmanager
def use_api_key(api_key: Optional[str]) -> Iterator[None]:
    """Backward-compatible helper scoping a per-request Gemini API key."""
    with use_ai_context(api_key=api_key, model=None, using_beta_key=False):
        yield


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------

class StrategistOutput(BaseModel):
    company_summary: str = Field(
        ...,
        description="2 concise sentences explaining what the company builds or sells",
    )
    ats_keywords: List[str] = Field(
        ...,
        description="Exact list of 8 to 10 high-signal ATS keywords/skills for this company and role",
    )
    recommended_angle: str = Field(
        ...,
        description="Short strategic positioning angle (e.g. 'Product & GTM', 'Data Analytics & SQL', or 'Computer Vision & AI')",
    )
    outreach_hook: str = Field(
        ...,
        description="1 specific, factual insight about the company to anchor the cold email and LinkedIn DM",
    )


class TailoredProject(BaseModel):
    id: str = Field(..., description="Exact project id from master_data.json")
    tailored_bullets: List[str] = Field(
        ...,
        description="2 to 3 concise Action + Metric + Impact bullets grounded strictly in master_data facts",
    )


class SkillCategory(BaseModel):
    category: str = Field(..., description="Skill group name")
    items: List[str] = Field(
        ...,
        description="Verified skills from master_data.json ordered by relevance",
    )


class ExperienceOverride(BaseModel):
    index: int = Field(..., description="Zero-based index in master_data.experience")
    selected_bullets: List[str] = Field(
        ...,
        description="Action + Metric + Impact bullets grounded strictly in that locked experience entry",
    )


class TailoredPackage(BaseModel):
    company_name: str = Field(..., description="Clean company name")
    company_summary: str = Field(..., description="1-2 sentence summary of what the company builds")
    role_focus: str = Field(..., description="Target role or positioning angle")
    headline: str = Field(
        default="",
        description="Optional short resume subtitle tailored to the role (max 8 words, grounded in candidate degree/experience)",
    )
    brand_accent_hex: str = Field(
        default=DEFAULT_ACCENT_HEX,
        description="6-character uppercase hex color without '#' matching the company's tasteful brand accent (readable on white, e.g. 1E5AA8)",
    )
    tailored_summary: str = Field(
        ...,
        description="Concise 1-2 line resume summary (max 38 words) aligned to the company and recommended angle",
    )
    selected_project_ids: List[str] = Field(
        ...,
        description="Top 3 exact project IDs from master_data.json ordered by relevance to recommended_angle",
    )
    tailored_projects: List[TailoredProject] = Field(
        ...,
        description="Tailored Action + Metric + Impact bullets matching selected_project_ids in the same order",
    )
    skill_categories: List[SkillCategory] = Field(
        ...,
        description="Skill categories strictly using verified skills from master_data.json, reordered by relevance",
    )
    experience_overrides: List[ExperienceOverride] = Field(
        default_factory=list,
        description="Tailored 3 crisp bullets per locked experience entry (18-24 words each, **bold** key metrics/outcomes)",
    )
    leadership: List[str] = Field(
        default_factory=list,
        description="Clean array of 1-line leadership bullets grounded in master_data.leadership with **bolded** roles/scope/metrics",
    )
    achievements: List[str] = Field(
        default_factory=list,
        description="Clean array of 1-line achievement bullets grounded in master_data.achievements with **bolded** ranks/metrics",
    )
    cold_email_subject: str = Field(
        ...,
        description="Short, specific, non-spammy subject line (4-9 words)",
    )
    cold_email_body: str = Field(
        ...,
        description="Personalized cold email in plain text (90-150 words) anchored on outreach_hook",
    )
    linkedin_dm: str = Field(
        ...,
        description="Concise, human LinkedIn message (under 360 characters) referencing outreach_hook",
    )
    tailoring_notes: List[str] = Field(
        ...,
        description="3-4 short bullets explaining project selection, angle, and keyword strategy",
    )


class BulletRevisionOutput(BaseModel):
    tailored_summary: str = Field(..., description="Tightened or keyword-enriched summary")
    tailored_projects: List[TailoredProject] = Field(
        ...,
        description="Updated project bullets preserving every original project id",
    )
    experience_overrides: List[ExperienceOverride] = Field(
        ...,
        description="Updated experience bullets preserving every original index",
    )
    revision_notes: List[str] = Field(
        default_factory=list,
        description="Brief notes describing what was adjusted",
    )


# ---------------------------------------------------------------------------
# System Instructions
# ---------------------------------------------------------------------------

STRATEGIST_INSTRUCTION = """You are a senior technical recruiting strategist and ATS specialist.
Analyze the target company context and role to extract:
1. A crisp 2-sentence company summary grounded strictly in the provided text.
2. 8 to 10 exact, high-signal ATS keywords/skills relevant to this company and role. Prefer concise 1-3 word phrases (e.g. "Python", "SQL", "Data Analysis", "EDA", "Model Evaluation", "FastAPI").
3. A clear recommended positioning angle.
4. One concrete outreach hook rooted in a specific product, mission, or initiative from the context.
Return plain text inside JSON strings (no markdown).
"""

WRITER_INSTRUCTION = """You are a precise, grounded technical resume editor and outreach copywriter.
STRICT ZERO-HALLUCINATION & QUALITY RULES:
1. NEVER invent companies, degrees, dates, job titles, certifications, tools, skills, or numeric metrics that are not present in master_data.json.
2. Only pick project IDs that exist in master_data.json -> projects[].id.
3. Only list skills/tools in skill_categories that genuinely appear in master_data.json (skills, experience.technologies, or projects.tech_stack).
4. BOLD KEY METRICS & IMPACT: In resume bullets (experience, projects, leadership, achievements), wrap all key numbers, percentages, accuracy/revenue figures, and 1-2 high-signal tools/outcomes in **...** (max 2-3 bold phrases per bullet). Use literal '%' characters (never write the word "percent").
5. FULL-PAGE DENSITY: Write 2-3 crisp bullets per experience and selected project (roughly 16-22 words each) so both columns of the 2-column resume stay balanced and fill 90-95% of Page 1 without overflowing to Page 2.
6. NO BUZZWORD STUFFING: Never force corporate/PM jargon (e.g. "backlog prioritization", "roadmap execution", "product vision", "cross-functional synergy") onto solo coding or research projects. Keep ML/CV builds authentic and technical; map product/business keywords ONLY to real product or venture experience.
7. NO PHRASE REPETITION: Never repeat the same phrase (e.g. "data-informed decisions", "end-to-end pipeline", "actionable insights") more than once across the entire resume.
8. STRUCTURED LEADERSHIP & ACHIEVEMENTS: Return leadership and achievements as clean arrays of 1-line bullet strings covering ALL entries from master_data.leadership and master_data.achievements (do not drop any) with **bolded** roles/ranks and concrete scope/metrics. Always keep currency labels (Rs., INR, â‚¹, $) attached to money figures.
9. Keep cold emails natural, plain text (NO **bold** markdown inside emails or LinkedIn DMs), concise (90-150 words), and anchored on strategist.outreach_hook. Keep LinkedIn DMs under 360 characters.
"""

CRITIC_REPAIR_INSTRUCTION = """You are a strict ATS resume editor performing a surgical single-pass revision.
STRICT RULES:
1. NEVER invent or remove real numbers, percentages, dataset sizes, counts, currency labels (Rs., INR, â‚¹, $), or metrics. Use literal '%' (never "percent").
2. Preserve **...** bolding around key metrics/outcomes (max 2-3 bold phrases per bullet).
3. NEVER add tools, technologies, companies, skills, or PM buzzwords that do not truthfully belong in master_data.json.
4. Keep all project IDs and experience indices exactly as given. No leading bullet symbols (-, *).
"""


# ---------------------------------------------------------------------------
# Helpers & Gemini Retry Caller
# ---------------------------------------------------------------------------

def _strip_markdown(text: str, keep_bold: bool = False) -> str:
    cleaned = (text or "").strip()
    if not keep_bold:
        cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__(.+?)__", r"\1", cleaned)
    cleaned = re.sub(r"^[\-\*\â€¢]\s+", "", cleaned)
    return cleaned.strip()


def _normalize_token(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\+\#\.\-/ ]+", " ", (text or "").lower())).strip()


def sanitize_accent_hex(value: str) -> str:
    raw = (value or "").strip().lstrip("#").upper()
    if re.fullmatch(r"[0-9A-F]{6}", raw):
        # Avoid overly bright/unreadable colors on white paper (luminance guard)
        r, g, b = int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)
        luminance = 0.299 * r + 0.587 * g + 0.114 * b
        if luminance <= 190:
            return raw
    return DEFAULT_ACCENT_HEX


def _build_client():
    request_key = (_REQUEST_API_KEY.get() or "").strip()
    if config.HOSTED_MODE:
        if not request_key:
            raise RuntimeError(
                "Missing Gemini API key. Paste your free key in the top banner (sent via X-Gemini-API-Key)."
            )
        api_key = request_key
    else:
        api_key = request_key or config.GEMINI_API_KEY
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is missing. Copy .env.example to .env and add your Gemini API key."
            )
    from google import genai

    return genai.Client(api_key=api_key)


def _call_gemini_structured(
    prompt: str,
    schema: type[BaseModel],
    system_instruction: str,
    temperature: float = 0.25,
) -> Tuple[dict, str]:
    """Call Gemini with strict Pydantic JSON schema, 429/503 retry, and model fallback."""
    from google.genai import types

    client = _build_client()
    using_beta = _USING_BETA_KEY.get()
    request_model = (_REQUEST_MODEL.get() or "").strip()

    candidates: List[str] = []
    if using_beta:
        # Force lightweight model on the shared beta key (never fall back to heavier models).
        candidates = [config.FREE_BETA_MODEL]
    elif request_model:
        # User-supplied BYOK model (or explicit request override).
        candidates = [request_model]
        for m in config.GEMINI_FALLBACK_MODELS:
            if m and m not in candidates:
                candidates.append(m)
    else:
        for m in [config.GEMINI_MODEL, *config.GEMINI_FALLBACK_MODELS]:
            if m and m not in candidates:
                candidates.append(m)

    gen_config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        response_mime_type="application/json",
        response_schema=schema,
        temperature=temperature,
    )

    last_exc: Optional[Exception] = None
    saw_rate_limit = False
    for idx, model_name in enumerate(candidates):
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=gen_config,
                )
                parsed_obj = getattr(response, "parsed", None)
                if parsed_obj is not None:
                    return parsed_obj.model_dump(), model_name
                text = (response.text or "").strip()
                if not text:
                    raise RuntimeError(f"Gemini model {model_name} returned an empty response.")
                return json.loads(text), model_name
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                is_rate_limit = any(tok in msg for tok in ("429", "RESOURCE_EXHAUSTED", "rate limit"))
                is_transient = is_rate_limit or any(
                    tok in msg for tok in ("503", "UNAVAILABLE", "high demand")
                )
                if is_rate_limit:
                    saw_rate_limit = True
                if not is_transient:
                    raise
                if attempt == 0:
                    time.sleep(1.5 if is_rate_limit else 1.2)
                    continue
        if idx < len(candidates) - 1:
            time.sleep(0.8)

    if using_beta and saw_rate_limit:
        raise BetaRateLimitError(BETA_QUOTA_MESSAGE)

    raise RuntimeError(
        f"All Gemini models are temporarily unavailable ({', '.join(candidates)}). "
        f"Please wait a few seconds and try again. Last error: {last_exc}"
    )


# ---------------------------------------------------------------------------
# Deterministic Hallucination Check & ATS Match Scoring
# ---------------------------------------------------------------------------

def _build_verified_skill_vocab(master_data: dict) -> set[str]:
    """Build normalized set of verified skills/tools from master_data.json."""
    vocab: set[str] = set()

    def _add(item: str) -> None:
        norm = _normalize_token(item)
        if not norm:
            return
        vocab.add(norm)
        # Also index parenthetical sub-terms, e.g. "Foundation Models (MobileSAM)" -> "mobilesam"
        for m in re.findall(r"\(([^)]+)\)", item):
            sub = _normalize_token(m)
            if sub:
                vocab.add(sub)
        stripped = _normalize_token(re.sub(r"\([^)]*\)", "", item))
        if stripped:
            vocab.add(stripped)

    for items in master_data.get("skills", {}).values():
        if isinstance(items, list):
            for s in items:
                _add(str(s))
    for exp in master_data.get("experience", []):
        raw_tech = exp.get("technologies", [])
        if isinstance(raw_tech, list):
            for t in raw_tech:
                _add(str(t))
        elif isinstance(raw_tech, str):
            for t in raw_tech.split(","):
                _add(t)
    for proj in master_data.get("projects", []):
        for t in proj.get("tech_stack", []):
            _add(str(t))
        for kw in proj.get("keywords", []):
            _add(str(kw))
    return vocab


def _preserve_rupee_prefixes(text: str, master_data: dict) -> str:
    """Restore 'Rs. ' before known large â‚¹ amounts if an LLM pass drops the currency label."""
    if not text:
        return text
    # Collect exact comma-formatted rupee amounts from master_data (e.g. 20,000 / 65,000)
    raw_master = json.dumps(master_data, ensure_ascii=False)
    amounts = sorted(set(re.findall(r"â‚¹(\d{1,3}(?:,\d{3})+)", raw_master)), key=len, reverse=True)
    out = text
    for amt in amounts:
        # Only prepend Rs. when not already preceded by Rs., INR, â‚¹, or $
        out = re.sub(
            rf"(?<!Rs\.\s)(?<!Rs\.~)(?<!INR\s)(?<!â‚¹)(?<!\$)\b{re.escape(amt)}\b",
            f"Rs. {amt}",
            out,
        )
    return out


def verify_and_sanitize_tailored(
    raw: dict,
    master_data: dict,
    compact: bool = False,
) -> Tuple[dict, dict]:
    """Deterministic hallucination guard: validate project IDs and strip unverified skills."""
    projects_by_id = {p["id"]: p for p in master_data.get("projects", []) if p.get("id")}
    verified_vocab = _build_verified_skill_vocab(master_data)
    max_projects = 3
    max_proj_bullets = 3

    dropped_project_ids: List[str] = []
    selected_ids: List[str] = []
    for pid in raw.get("selected_project_ids", []):
        if pid in projects_by_id:
            if pid not in selected_ids:
                selected_ids.append(pid)
        elif pid:
            dropped_project_ids.append(str(pid))
        if len(selected_ids) >= max_projects:
            break

    if not selected_ids:
        selected_ids = list(projects_by_id.keys())[:max_projects]

    tailored_map = {}
    for item in raw.get("tailored_projects", []):
        pid = item.get("id")
        bullets = [
            _preserve_rupee_prefixes(_strip_markdown(b, keep_bold=True), master_data)
            for b in item.get("tailored_bullets", [])
            if _strip_markdown(b, keep_bold=True)
        ]
        if pid in projects_by_id and bullets:
            tailored_map[pid] = bullets[:max_proj_bullets]

    clean_tailored_projects = []
    for pid in selected_ids:
        bullets = tailored_map.get(pid) or [
            _preserve_rupee_prefixes(_strip_markdown(b, keep_bold=True), master_data)
            for b in projects_by_id[pid].get("bullets", [])
        ][:max_proj_bullets]
        clean_tailored_projects.append({"id": pid, "tailored_bullets": bullets})

    # Validate experience overrides
    exp_list = master_data.get("experience", [])
    clean_exp_overrides = []
    seen_idx = set()
    for ov in raw.get("experience_overrides", []):
        idx = ov.get("index")
        if isinstance(idx, int) and 0 <= idx < len(exp_list) and idx not in seen_idx:
            bullets = [
                _preserve_rupee_prefixes(_strip_markdown(b, keep_bold=True), master_data)
                for b in ov.get("selected_bullets", [])
                if _strip_markdown(b, keep_bold=True)
            ]
            if bullets:
                limit = 3
                clean_exp_overrides.append({"index": idx, "selected_bullets": bullets[:limit]})
                seen_idx.add(idx)

    # Strip any skill that does not exist in master_data.json
    stripped_skills: List[str] = []
    clean_skills = []
    for cat in raw.get("skill_categories", []):
        name = _strip_markdown(cat.get("category", ""))
        kept: List[str] = []
        seen_in_cat: set[str] = set()
        for skill in cat.get("items", []):
            s_clean = _strip_markdown(skill)
            if not s_clean:
                continue
            norm = _normalize_token(s_clean)
            if not norm or norm in seen_in_cat:
                continue
            # Check exact match or parenthetical-stripped match against verified vocab
            base_norm = _normalize_token(re.sub(r"\([^)]*\)", "", s_clean))
            is_verified = (norm in verified_vocab) or (base_norm and base_norm in verified_vocab)
            if is_verified:
                kept.append(s_clean)
                seen_in_cat.add(norm)
            else:
                stripped_skills.append(s_clean)
        if name and kept:
            clean_skills.append({"category": name, "items": kept})

    if not clean_skills:
        for name, items in master_data.get("skills", {}).items():
            if items:
                clean_skills.append({"category": name, "items": list(items)})

    linkedin_dm = (raw.get("linkedin_dm") or "").strip()
    if len(linkedin_dm) > 500:
        linkedin_dm = linkedin_dm[:497].rstrip() + "..."

    headline = _strip_markdown(raw.get("headline", "")) or master_data.get("profile", {}).get("headline", "")
    accent_hex = sanitize_accent_hex(raw.get("brand_accent_hex", DEFAULT_ACCENT_HEX))

    clean_leadership = [
        _strip_markdown(str(item), keep_bold=True)
        for item in (raw.get("leadership") or [])
        if _strip_markdown(str(item), keep_bold=True)
    ]
    clean_achievements = [
        _strip_markdown(str(item), keep_bold=True)
        for item in (raw.get("achievements") or [])
        if _strip_markdown(str(item), keep_bold=True)
    ]

    sanitized = {
        "company_name": _strip_markdown(raw.get("company_name", "")) or "Target Company",
        "company_summary": _strip_markdown(raw.get("company_summary", "")),
        "role_focus": _strip_markdown(raw.get("role_focus", "")),
        "headline": headline,
        "brand_accent_hex": accent_hex,
        "tailored_summary": _strip_markdown(raw.get("tailored_summary", ""), keep_bold=True),
        "selected_project_ids": selected_ids,
        "tailored_projects": clean_tailored_projects,
        "skill_categories": clean_skills,
        "experience_overrides": clean_exp_overrides,
        "leadership": clean_leadership,
        "achievements": clean_achievements,
        "cold_email_subject": _strip_markdown(raw.get("cold_email_subject", "")),
        "cold_email_body": _strip_markdown(raw.get("cold_email_body") or ""),
        "linkedin_dm": _strip_markdown(linkedin_dm),
        "tailoring_notes": [
            _strip_markdown(n) for n in raw.get("tailoring_notes", []) if _strip_markdown(n)
        ],
    }

    report = {
        "dropped_project_ids": dropped_project_ids,
        "stripped_skills": sorted(set(stripped_skills)),
        "passed_clean": not dropped_project_ids and not stripped_skills,
    }
    return sanitized, report


def _sanitize_tailored(raw: dict, master_data: dict, compact: bool = False) -> dict:
    """Backward-compatible helper returning only the sanitized dict."""
    sanitized, _ = verify_and_sanitize_tailored(raw, master_data, compact=compact)
    return sanitized


def _collect_resume_search_text(tailored: dict, master_data: dict) -> str:
    """Flatten every piece of text rendered on the tailored resume for ATS matching."""
    parts: List[str] = []
    profile = master_data.get("profile", {})
    parts.append(tailored.get("headline") or profile.get("headline", ""))
    parts.append(tailored.get("tailored_summary") or profile.get("default_summary", ""))

    exp_overrides = {
        ov["index"]: ov["selected_bullets"]
        for ov in tailored.get("experience_overrides", [])
        if isinstance(ov.get("index"), int)
    }
    for idx, exp in enumerate(master_data.get("experience", [])):
        parts.extend([exp.get("role", ""), exp.get("company", "")])
        tech = exp.get("technologies", [])
        parts.append(" ".join(tech) if isinstance(tech, list) else str(tech))
        parts.extend(exp_overrides.get(idx) or exp.get("bullets", []))

    projects_by_id = {p["id"]: p for p in master_data.get("projects", []) if p.get("id")}
    tailored_proj_map = {
        tp["id"]: tp.get("tailored_bullets", []) for tp in tailored.get("tailored_projects", [])
    }
    for pid in tailored.get("selected_project_ids", []):
        base = projects_by_id.get(pid)
        if not base:
            continue
        parts.append(base.get("name", ""))
        parts.append(" ".join(base.get("tech_stack", [])))
        parts.extend(tailored_proj_map.get(pid) or base.get("bullets", []))

    for cat in tailored.get("skill_categories", []):
        parts.append(cat.get("category", ""))
        parts.extend(cat.get("items", []))

    for edu in master_data.get("education", []):
        parts.extend([edu.get("degree", ""), edu.get("institution", ""), edu.get("details", "")])
    for lead in master_data.get("leadership", []):
        parts.extend([lead.get("title", ""), lead.get("organization", ""), lead.get("description", "")])
    parts.extend(master_data.get("achievements", []))

    return " \n ".join(str(p) for p in parts if p)


def _keyword_in_text(keyword: str, normalized_haystack: str) -> bool:
    kw_norm = _normalize_token(keyword)
    if not kw_norm:
        return False
    # Exact boundary-aware check avoids matching "c" inside "project"
    pattern = r"(?<![a-z0-9])" + re.escape(kw_norm) + r"(?![a-z0-9])"
    if re.search(pattern, normalized_haystack):
        return True
    # Also allow hyphen/space-insensitive match (e.g. "data-driven" vs "data driven")
    if "-" in kw_norm:
        alt = kw_norm.replace("-", " ")
        if re.search(r"(?<![a-z0-9])" + re.escape(alt) + r"(?![a-z0-9])", normalized_haystack):
            return True
    return False


def compute_ats_match(tailored: dict, master_data: dict, ats_keywords: List[str]) -> dict:
    """Case-insensitive ATS keyword coverage check against the tailored resume text."""
    # Deduplicate keywords preserving order
    clean_keywords: List[str] = []
    seen = set()
    for kw in ats_keywords:
        c = _strip_markdown(kw)
        n = _normalize_token(c)
        if c and n and n not in seen:
            clean_keywords.append(c)
            seen.add(n)

    haystack = _normalize_token(_collect_resume_search_text(tailored, master_data))
    matched: List[str] = []
    missing: List[str] = []
    for kw in clean_keywords:
        if _keyword_in_text(kw, haystack):
            matched.append(kw)
        else:
            missing.append(kw)

    total = len(clean_keywords)
    score_pct = round((len(matched) / total) * 100) if total else 0
    return {
        "ats_keywords": clean_keywords,
        "matched_keywords": matched,
        "missing_keywords": missing,
        "matched_count": len(matched),
        "total_count": total,
        "ats_score_pct": score_pct,
    }


# ---------------------------------------------------------------------------
# Step 1: Strategist Agent
# ---------------------------------------------------------------------------

def run_strategist(
    company_url: str,
    company_context: str,
    target_role: str = "",
    extra_context: str = "",
    linkedin_hook: str = "",
) -> Tuple[dict, str]:
    """Step 1: Extract company summary, 8-10 ATS keywords, angle, and outreach hook."""
    prompt = f"""Analyze this target company and role to build an ATS tailoring strategy.

COMPANY URL: {company_url or "Not provided"}
TARGET ROLE: {target_role or "Infer the best-fit software / data / AI / product role from the context"}
OPTIONAL LINKEDIN HOOK / NOTE: {linkedin_hook or "None provided"}

COMPANY WEBSITE CONTEXT:
\"\"\"
{company_context[:14000]}
\"\"\"

ADDITIONAL JOB DESCRIPTION / USER NOTES:
\"\"\"
{extra_context[:6000] if extra_context else "None provided."}
\"\"\"

Return:
- company_summary: 2 concise sentences on what the company builds/sells
- ats_keywords: 8 to 10 exact high-signal ATS keywords/skills for this company & role
- recommended_angle: short positioning angle
- outreach_hook: 1 specific factual insight about the company to anchor the cold email & LinkedIn DM
"""
    data, model_used = _call_gemini_structured(
        prompt=prompt,
        schema=StrategistOutput,
        system_instruction=STRATEGIST_INSTRUCTION,
        temperature=0.2,
    )
    cleaned_kws = []
    seen = set()
    for kw in data.get("ats_keywords", []):
        c = _strip_markdown(kw)
        n = _normalize_token(c)
        if c and n and n not in seen:
            cleaned_kws.append(c)
            seen.add(n)
    strategy = {
        "company_summary": _strip_markdown(data.get("company_summary", "")),
        "ats_keywords": cleaned_kws[:10],
        "recommended_angle": _strip_markdown(data.get("recommended_angle", "")),
        "outreach_hook": _strip_markdown(data.get("outreach_hook", "")),
    }
    return strategy, model_used


# ---------------------------------------------------------------------------
# Step 2: Writer Agent
# ---------------------------------------------------------------------------

def run_writer(
    master_data: dict,
    strategist: dict,
    company_url: str = "",
    target_role: str = "",
    recruiter_name: str = "",
    compact: bool = False,
) -> Tuple[dict, str]:
    """Step 2: Generate tailored resume JSON, cold email, LinkedIn DM, and accent hex."""
    candidate_name = master_data.get("profile", {}).get("name", "the candidate")
    greeting_hint = (
        f"Address the recruiter by first name ({recruiter_name.split()[0]})."
        if recruiter_name.strip()
        else "Use a natural greeting such as 'Hi there,' or 'Hi team,' (no bracketed placeholders)."
    )
    num_available = len(master_data.get("projects", []))
    pick_clause = (
        f"Order all {num_available} available projects by relevance to recommended_angle"
        if num_available <= 3
        else "Select the top 3 projects from master_data.json that best match recommended_angle"
    )
    bullet_budget = "2 concise bullets per project" if compact else "2-3 concise bullets per project"

    prompt = f"""Write a tailored 1-page resume package and outreach messages using the strategy below.

COMPANY URL: {company_url or "Not provided"}
TARGET ROLE: {target_role or strategist.get("recommended_angle", "")}
RECRUITER NAME: {recruiter_name or "Not provided"}
GREETING INSTRUCTION: {greeting_hint}
SIGN-OFF NAME: {candidate_name}

STRATEGIST OUTPUT:
```json
{json.dumps(strategist, indent=2)}
```

MASTER CANDIDATE BANK (LOCKED FACTS â€” ZERO HALLUCINATION):
```json
{json.dumps(master_data, indent=2)}
```

INSTRUCTIONS:
- {pick_clause}, with 2-3 crisp bullets per project (16-22 words each).
- For experience_overrides, reference EVERY experience entry (up to 3) by its 0-based index with 2-3 crisp bullets each (16-22 words each), so the 2-column resume fills 90-95% of Page 1 without overflowing.
- Wrap all key metrics, percentages (literal '%', never 'percent'), accuracy/revenue figures, and 1-2 high-signal tools/outcomes per bullet in **...** (max 2-3 bold phrases per bullet).
- Do NOT force corporate/PM jargon ("backlog prioritization", "roadmap execution", "product vision") onto solo coding or research projects. Keep ML/CV builds authentic and technical; map product/business keywords only to product or venture work.
- Do NOT repeat any distinctive phrase (e.g., "data-informed decisions") more than once across the resume.
- Return leadership and achievements as clean arrays of 1-line bullet strings grounded in master_data.json, with **bolded** roles/ranks and concrete scope/metrics.
- For skill_categories, ONLY include skills/tools that genuinely appear in master_data.json (do NOT invent new skills). Reorder categories and items so relevant ones appear first.
- Tailor headline (max 8 words, strictly grounded in candidate background) and set brand_accent_hex (6 hex chars without '#', readable on white).
- Anchor both cold_email_body (90-150 words, plain text, no **bold**) and linkedin_dm (under 360 chars, plain text) on strategist.outreach_hook. Mention the tailored resume is attached in the cold email and sign off with "{candidate_name}".
"""
    raw, model_used = _call_gemini_structured(
        prompt=prompt,
        schema=TailoredPackage,
        system_instruction=WRITER_INSTRUCTION,
        temperature=0.3,
    )
    # Keep strategist company_summary as fallback if Writer omitted it
    if not raw.get("company_summary") and strategist.get("company_summary"):
        raw["company_summary"] = strategist["company_summary"]
    return raw, model_used


# ---------------------------------------------------------------------------
# Step 3 Repair Helpers
# ---------------------------------------------------------------------------

def trim_resume_bullets(tailored: dict, master_data: dict) -> Tuple[dict, str]:
    """Lightweight Gemini step: trim ~15% of character length without dropping metrics."""
    payload = {
        "tailored_summary": tailored.get("tailored_summary", ""),
        "tailored_projects": tailored.get("tailored_projects", []),
        "experience_overrides": tailored.get("experience_overrides")
        or [
            {"index": idx, "selected_bullets": exp.get("bullets", [])}
            for idx, exp in enumerate(master_data.get("experience", []))
        ],
    }
    prompt = f"""The compiled resume overflowed to more than 1 page.
Shorten the text below by roughly 15% total character length so it fits comfortably on ONE page.
CRITICAL: Preserve EVERY numeric metric, percentage, count, dataset size, project id, and experience index. Remove filler words only.

CURRENT CONTENT:
```json
{json.dumps(payload, indent=2)}
```
"""
    revised, model_used = _call_gemini_structured(
        prompt=prompt,
        schema=BulletRevisionOutput,
        system_instruction=CRITIC_REPAIR_INSTRUCTION,
        temperature=0.15,
    )
    updated = dict(tailored)
    if revised.get("tailored_summary"):
        updated["tailored_summary"] = revised["tailored_summary"]
    if revised.get("tailored_projects"):
        updated["tailored_projects"] = revised["tailored_projects"]
    if revised.get("experience_overrides"):
        updated["experience_overrides"] = revised["experience_overrides"]
    return updated, model_used


def boost_missing_keywords(
    tailored: dict,
    master_data: dict,
    missing_keywords: List[str],
) -> Tuple[dict, str]:
    """Weave 2-3 missing ATS keywords truthfully using only facts in master_data.json."""
    payload = {
        "tailored_summary": tailored.get("tailored_summary", ""),
        "tailored_projects": tailored.get("tailored_projects", []),
        "experience_overrides": tailored.get("experience_overrides")
        or [
            {"index": idx, "selected_bullets": exp.get("bullets", [])}
            for idx, exp in enumerate(master_data.get("experience", []))
        ],
    }
    prompt = f"""The tailored resume currently misses several ATS keywords.
Try to naturally incorporate 2 to 3 of these missing keywords into the summary or existing bullets ONLY where they truthfully reflect the candidate's actual work in master_data.json.
If a missing keyword does NOT truthfully apply to the candidate's work, LEAVE IT OUT â€” never fabricate.
Keep length similar so the resume stays strictly 1 page, and preserve all real metrics.

MISSING KEYWORDS:
{json.dumps(missing_keywords[:8], indent=2)}

CURRENT TAILORED CONTENT:
```json
{json.dumps(payload, indent=2)}
```

MASTER CANDIDATE BANK (GROUND TRUTH):
```json
{json.dumps(master_data, indent=2)}
```
"""
    revised, model_used = _call_gemini_structured(
        prompt=prompt,
        schema=BulletRevisionOutput,
        system_instruction=CRITIC_REPAIR_INSTRUCTION,
        temperature=0.2,
    )
    updated = dict(tailored)
    if revised.get("tailored_summary"):
        updated["tailored_summary"] = revised["tailored_summary"]
    if revised.get("tailored_projects"):
        updated["tailored_projects"] = revised["tailored_projects"]
    if revised.get("experience_overrides"):
        updated["experience_overrides"] = revised["experience_overrides"]
    return updated, model_used


# ---------------------------------------------------------------------------
# Step 3: Critic & Auto-Fix Compile Loop
# ---------------------------------------------------------------------------

def run_critic_and_compile(
    raw_tailored: dict,
    master_data: dict,
    strategist: dict,
    company_name: str = "",
    target_role: str = "",
    compact: bool = False,
    max_retries: int = MAX_CRITIC_RETRIES,
    compile_fn: Optional[Callable[..., dict]] = None,
    initial_trace: Optional[List[str]] = None,
    output_dir: Optional[Path] = None,
) -> dict:
    """Verify hallucinations, score ATS match, compile PDF, and auto-fix up to max_retries."""
    cap = min(int(max_retries), MAX_CRITIC_RETRIES)
    compiler = compile_fn or resume_builder.generate_resume
    ats_keywords = strategist.get("ats_keywords", [])

    trace: List[str] = list(initial_trace or [])
    models_used: List[str] = []
    compact_flag = compact
    retry_count = 0
    auto_trims = 0
    keyword_boosts = 0
    did_boost = False
    stem_override: Optional[str] = None

    # Initial deterministic hallucination check + ATS score + compile
    sanitized, hall_report = verify_and_sanitize_tailored(
        raw_tailored, master_data, compact=compact_flag
    )
    if hall_report["stripped_skills"] or hall_report["dropped_project_ids"]:
        parts = []
        if hall_report["stripped_skills"]:
            parts.append(f"stripped {len(hall_report['stripped_skills'])} unverified skill(s)")
        if hall_report["dropped_project_ids"]:
            parts.append(f"dropped {len(hall_report['dropped_project_ids'])} invalid project ID(s)")
        trace.append(f"Hallucination check ({', '.join(parts)})")
    else:
        trace.append("Hallucination check (clean)")

    ats = compute_ats_match(sanitized, master_data, ats_keywords)
    resume_result = compiler(
        master_data=master_data,
        tailored=sanitized,
        company_name=company_name or sanitized.get("company_name", ""),
        target_role=target_role or sanitized.get("role_focus", ""),
        compact=compact_flag,
        auto_compact_retry=False,
        stem_override=stem_override,
        output_dir=output_dir,
    )
    stem_override = resume_result.get("stem")

    # Bounded self-correction loop (strictly capped at max_retries <= 2)
    while retry_count < cap and resume_result.get("compiled"):
        page_count = resume_result.get("page_count") or 0
        if page_count > 1:
            retry_count += 1
            auto_trims += 1
            # Switch to tighter spacing on retry 2 if trimming alone wasn't enough
            if retry_count >= 2:
                compact_flag = True
            trimmed_raw, used_model = trim_resume_bullets(sanitized, master_data)
            models_used.append(used_model)
            sanitized, r_hall = verify_and_sanitize_tailored(
                trimmed_raw, master_data, compact=compact_flag
            )
            hall_report["stripped_skills"] = sorted(
                set(hall_report["stripped_skills"]) | set(r_hall["stripped_skills"])
            )
            hall_report["passed_clean"] = (
                not hall_report["dropped_project_ids"] and not hall_report["stripped_skills"]
            )
            ats = compute_ats_match(sanitized, master_data, ats_keywords)
            resume_result = compiler(
                master_data=master_data,
                tailored=sanitized,
                company_name=company_name or sanitized.get("company_name", ""),
                target_role=target_role or sanitized.get("role_focus", ""),
                compact=compact_flag,
                auto_compact_retry=False,
                stem_override=stem_override,
                output_dir=output_dir,
            )
            trace.append(
                f"Auto-trim #{auto_trims} ({'compact' if compact_flag else 'normal'}) -> "
                f"{resume_result.get('page_count', '?')}p, ATS {ats['ats_score_pct']}%"
            )
            continue

        if (
            page_count == 1
            and ats["ats_score_pct"] < MIN_ATS_SCORE_FOR_BOOST
            and not did_boost
            and retry_count == 0
            and ats["missing_keywords"]
        ):
            retry_count += 1
            keyword_boosts += 1
            did_boost = True
            prev_score = ats["ats_score_pct"]
            boosted_raw, used_model = boost_missing_keywords(
                sanitized, master_data, ats["missing_keywords"]
            )
            models_used.append(used_model)
            sanitized, r_hall = verify_and_sanitize_tailored(
                boosted_raw, master_data, compact=compact_flag
            )
            hall_report["stripped_skills"] = sorted(
                set(hall_report["stripped_skills"]) | set(r_hall["stripped_skills"])
            )
            hall_report["passed_clean"] = (
                not hall_report["dropped_project_ids"] and not hall_report["stripped_skills"]
            )
            ats = compute_ats_match(sanitized, master_data, ats_keywords)
            resume_result = compiler(
                master_data=master_data,
                tailored=sanitized,
                company_name=company_name or sanitized.get("company_name", ""),
                target_role=target_role or sanitized.get("role_focus", ""),
                compact=compact_flag,
                auto_compact_retry=False,
                stem_override=stem_override,
                output_dir=output_dir,
            )
            trace.append(
                f"Keyword boost ({prev_score}% -> {ats['ats_score_pct']}%) -> "
                f"{resume_result.get('page_count', '?')}p"
            )
            continue

        break

    # Final trace status
    if resume_result.get("compiled"):
        pc = resume_result.get("page_count")
        fixes = []
        if auto_trims:
            fixes.append(f"{auto_trims} auto-trim{'s' if auto_trims > 1 else ''}")
        if keyword_boosts:
            fixes.append(f"{keyword_boosts} keyword boost")
        suffix = f", {', '.join(fixes)}" if fixes else ""
        trace.append(f"Compiled ({pc} page{'s' if pc != 1 else ''}{suffix})")
    elif not resume_result.get("compiler_available"):
        trace.append(".tex ready (Tectonic unavailable)")
    else:
        trace.append("Compile failed")

    # Compact summary arrow chain for UI header
    short_steps = ["Strategist", "Writer"]
    if auto_trims:
        short_steps.append(f"Trim x{auto_trims}")
    if keyword_boosts:
        short_steps.append("Keyword Boost")
    if resume_result.get("compiled"):
        pc = resume_result.get("page_count")
        extra = f", {auto_trims} auto-trim" if auto_trims else (
            f", {keyword_boosts} boost" if keyword_boosts else ""
        )
        short_steps.append(f"Compiled ({pc} page{'s' if pc != 1 else ''}{extra})")
    else:
        short_steps.append(".tex Ready")

    return {
        "tailored": sanitized,
        "resume": resume_result,
        "strategist": strategist,
        "ats": ats,
        "hallucination_report": hall_report,
        "agent_trace": trace,
        "trace_summary": " -> ".join(short_steps),
        "retry_count": retry_count,
        "models_used": models_used,
    }


# ---------------------------------------------------------------------------
# Full 3-Step Pipeline Entrypoint + v1 Compatible Wrapper
# ---------------------------------------------------------------------------

def run_ats_agent(
    master_data: dict,
    company_url: str,
    company_context: str,
    target_role: str = "",
    extra_context: str = "",
    recruiter_name: str = "",
    linkedin_hook: str = "",
    compact: bool = False,
    output_dir: Optional[Path] = None,
) -> dict:
    """Execute the full 3-step self-correcting ATS Resume Agent."""
    strategist, strat_model = run_strategist(
        company_url=company_url,
        company_context=company_context,
        target_role=target_role,
        extra_context=extra_context,
        linkedin_hook=linkedin_hook,
    )
    time.sleep(0.4)  # gentle pacing for free-tier RPM limits

    raw_tailored, writer_model = run_writer(
        master_data=master_data,
        strategist=strategist,
        company_url=company_url,
        target_role=target_role,
        recruiter_name=recruiter_name,
        compact=compact,
    )

    initial_trace = [
        f"Strategist ({len(strategist['ats_keywords'])} keywords, angle: {strategist['recommended_angle']})",
        f"Writer ({writer_model})",
    ]
    result = run_critic_and_compile(
        raw_tailored=raw_tailored,
        master_data=master_data,
        strategist=strategist,
        company_name=raw_tailored.get("company_name", ""),
        target_role=target_role or strategist.get("recommended_angle", ""),
        compact=compact,
        initial_trace=initial_trace,
        output_dir=output_dir,
    )
    result["models_used"] = [strat_model, writer_model, *result["models_used"]]
    return result


def tailor_application(
    master_data: dict,
    company_url: str,
    company_context: str,
    target_role: str = "",
    extra_context: str = "",
    recruiter_name: str = "",
    compact: bool = False,
) -> dict:
    """Backward-compatible wrapper returning the sanitized tailored dict."""
    strategist, _ = run_strategist(
        company_url=company_url,
        company_context=company_context,
        target_role=target_role,
        extra_context=extra_context,
    )
    raw, _ = run_writer(
        master_data=master_data,
        strategist=strategist,
        company_url=company_url,
        target_role=target_role,
        recruiter_name=recruiter_name,
        compact=compact,
    )
    sanitized, _ = verify_and_sanitize_tailored(raw, master_data, compact=compact)
    return sanitized


# ---------------------------------------------------------------------------
# Smart Resume Uploader Diff Extractor & Safe Deep-Merge
# ---------------------------------------------------------------------------

class ContactFieldUpdate(BaseModel):
    field: str = Field(
        ...,
        description="One of: phone, email, linkedin, github, portfolio, location, headline, name",
    )
    value: str = Field(..., description="Exact value from uploaded resume")


class DiffEducation(BaseModel):
    degree: str
    institution: str
    dates: str = ""
    location: str = ""
    details: str = ""


class DiffExperience(BaseModel):
    role: str
    company: str
    dates: str = ""
    location: str = ""
    technologies: List[str] = Field(default_factory=list)
    bullets: List[str] = Field(default_factory=list)


class DiffExperienceAddition(BaseModel):
    role: str = Field(..., description="Exact existing role name from master_data.experience")
    company: str = Field(..., description="Exact existing company name from master_data.experience")
    new_bullets: List[str] = Field(default_factory=list)
    new_technologies: List[str] = Field(default_factory=list)


class DiffProject(BaseModel):
    id: str = Field(default="", description="Short slug starting with proj_")
    name: str
    tagline: str = ""
    url: str = ""
    date: str = ""
    tech_stack: List[str] = Field(default_factory=list)
    keywords: List[str] = Field(default_factory=list)
    bullets: List[str] = Field(default_factory=list)


class DiffProjectAddition(BaseModel):
    id: str = Field(..., description="Exact existing project id from master_data.projects")
    name: str = Field(..., description="Exact existing project name from master_data.projects")
    new_bullets: List[str] = Field(default_factory=list)
    new_tech_stack: List[str] = Field(default_factory=list)
    url: str = Field(default="", description="Project URL only if missing in master_data and present in resume")


class DiffSkillGroup(BaseModel):
    category: str
    items: List[str] = Field(default_factory=list)


class DiffLeadership(BaseModel):
    title: str
    organization: str = ""
    description: str = ""


class MissingMasterDiff(BaseModel):
    contact_updates: List[ContactFieldUpdate] = Field(default_factory=list)
    education: List[DiffEducation] = Field(default_factory=list)
    experience: List[DiffExperience] = Field(default_factory=list)
    experience_additions: List[DiffExperienceAddition] = Field(default_factory=list)
    projects: List[DiffProject] = Field(default_factory=list)
    project_additions: List[DiffProjectAddition] = Field(default_factory=list)
    skills: List[DiffSkillGroup] = Field(default_factory=list)
    leadership: List[DiffLeadership] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


DIFF_EXTRACTOR_INSTRUCTION = """You compare an uploaded resume against the user's current master_data.json and return ONLY genuinely missing or new facts.
STRICT ZERO-DUPLICATE & ZERO-HALLUCINATION RULES:
1. NEVER return items that already exist in master_data.json (match case-insensitively by role/company/project title/degree/leadership title).
2. NEVER invent metrics, dates, URLs, skills, or bullet points that are not explicitly in the uploaded resume text.
3. For contact_updates, ONLY include a field if it is missing or a placeholder (like +91-XXXXXXXXXX or empty) in master_data.profile.
4. For experience_additions / project_additions, ONLY include genuinely NEW bullets, metrics, tools, or missing URLs that are NOT already covered in the corresponding master_data entry (ignore slight rewording of the same fact).
5. For skills, ONLY return skills that do NOT already appear anywhere in master_data.skills (case-insensitive). Reuse existing category names where possible.
6. If the uploaded resume has NO new information for a section, return an empty list [] for that section.
7. Plain text strings only (no markdown, no leading bullet characters).
"""

_STOPWORDS = {
    "a", "an", "the", "and", "or", "in", "on", "of", "to", "for", "with", "by", "at",
    "from", "as", "is", "are", "was", "were", "using", "via", "across", "including",
    "built", "developed", "implemented", "created", "designed", "performed", "generated",
}


def _norm_key(text: str) -> str:
    t = (text or "").lower().strip()
    t = t.replace("indian institute of technology", "iit")
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _is_placeholder(val: str) -> bool:
    s = (val or "").strip().lower()
    if not s:
        return True
    return any(tok in s for tok in ("xxxx", "yourhandle", "example.com", "your name"))


def _content_words(text: str) -> set[str]:
    words = set(re.findall(r"[a-z0-9]+", (text or "").lower()))
    return {w for w in words if len(w) > 1 and w not in _STOPWORDS}


def _is_similar_bullet(candidate: str, existing_list: List[str]) -> bool:
    cand_norm = _norm_key(candidate)
    if not cand_norm:
        return True
    cand_words = _content_words(candidate)
    for ex in existing_list:
        ex_norm = _norm_key(ex)
        if cand_norm == ex_norm or cand_norm in ex_norm or ex_norm in cand_norm:
            return True
        ex_words = _content_words(ex)
        if cand_words and ex_words:
            overlap = len(cand_words & ex_words)
            if overlap / max(1, min(len(cand_words), len(ex_words))) >= 0.72:
                return True
    return False


def _filter_missing_diff(raw_diff: dict, current_master: dict, resume_text: str) -> dict:
    """Deterministically enforce zero duplicates and zero overwrites against master_data.json."""
    resume_lower = (resume_text or "").lower()
    profile = current_master.get("profile", {})

    # 1. Contact updates: only fill missing or placeholder fields
    allowed_profile_fields = {"phone", "email", "linkedin", "github", "portfolio", "location", "headline", "name"}
    contact_updates = []
    seen_fields = set()
    for upd in raw_diff.get("contact_updates", []):
        field = (upd.get("field") or "").strip().lower()
        val = _strip_markdown(upd.get("value", ""))
        if field not in allowed_profile_fields or not val or field in seen_fields:
            continue
        cur_val = str(profile.get(field, "") or "")
        if _is_placeholder(cur_val) and not _is_placeholder(val):
            contact_updates.append({"field": field, "value": val})
            seen_fields.add(field)

    # 2. Education
    existing_edu = {
        (_norm_key(e.get("degree", "")), _norm_key(e.get("institution", "")))
        for e in current_master.get("education", [])
    }
    education = []
    for e in raw_diff.get("education", []):
        deg = _strip_markdown(e.get("degree", ""))
        inst = _strip_markdown(e.get("institution", ""))
        if not deg or not inst:
            continue
        if (_norm_key(deg), _norm_key(inst)) in existing_edu:
            continue
        education.append({
            "degree": deg,
            "institution": inst,
            "dates": _strip_markdown(e.get("dates", "")),
            "location": _strip_markdown(e.get("location", "")),
            "details": _strip_markdown(e.get("details", "")),
        })

    # 3. Experience (new)
    existing_exp = current_master.get("experience", [])
    existing_exp_pairs = {
        (_norm_key(e.get("company", "")), _norm_key(e.get("role", ""))) for e in existing_exp
    }
    experience = []
    for e in raw_diff.get("experience", []):
        role = _strip_markdown(e.get("role", ""))
        comp = _strip_markdown(e.get("company", ""))
        if not role and not comp:
            continue
        pair = (_norm_key(comp), _norm_key(role))
        if pair in existing_exp_pairs:
            continue
        # Fuzzy match company & role containment
        dup = False
        for ex in existing_exp:
            ec, er = _norm_key(ex.get("company", "")), _norm_key(ex.get("role", ""))
            if ec and _norm_key(comp) and (ec in _norm_key(comp) or _norm_key(comp) in ec):
                if er and _norm_key(role) and (er in _norm_key(role) or _norm_key(role) in er):
                    dup = True
                    break
        if dup:
            continue
        experience.append({
            "role": role,
            "company": comp,
            "dates": _strip_markdown(e.get("dates", "")),
            "location": _strip_markdown(e.get("location", "")),
            "technologies": [_strip_markdown(t) for t in e.get("technologies", []) if _strip_markdown(t)],
            "bullets": [_strip_markdown(b) for b in e.get("bullets", []) if _strip_markdown(b)],
        })

    # 4. Experience additions (missing bullets/tech on existing roles)
    experience_additions = []
    for add in raw_diff.get("experience_additions", []):
        rc = _norm_key(add.get("company", ""))
        rr = _norm_key(add.get("role", ""))
        match_exp = None
        for ex in existing_exp:
            ec, er = _norm_key(ex.get("company", "")), _norm_key(ex.get("role", ""))
            if (rc and ec and (rc == ec or rc in ec or ec in rc)) and (
                rr and er and (rr == er or rr in er or er in rr)
            ):
                match_exp = ex
                break
        if not match_exp:
            continue
        ex_bullets = list(match_exp.get("bullets", []))
        ex_tech = {_norm_key(t) for t in match_exp.get("technologies", [])}
        new_bullets = [
            _strip_markdown(b) for b in add.get("new_bullets", [])
            if _strip_markdown(b) and not _is_similar_bullet(b, ex_bullets)
        ]
        new_tech = [
            _strip_markdown(t) for t in add.get("new_technologies", [])
            if _strip_markdown(t) and _norm_key(t) not in ex_tech
        ]
        if new_bullets or new_tech:
            experience_additions.append({
                "role": match_exp.get("role", ""),
                "company": match_exp.get("company", ""),
                "new_bullets": new_bullets,
                "new_technologies": new_tech,
            })

    # 5. Projects (new)
    existing_projects = current_master.get("projects", [])
    existing_proj_ids = {p.get("id", "") for p in existing_projects if p.get("id")}
    existing_proj_names = [_norm_key(p.get("name", "")) for p in existing_projects if p.get("name")]
    used_ids = set(existing_proj_ids)
    projects = []
    for p in raw_diff.get("projects", []):
        name = _strip_markdown(p.get("name", ""))
        if not name:
            continue
        nn = _norm_key(name)
        if any(nn == en or (len(en) > 6 and (en in nn or nn in en)) for en in existing_proj_names):
            continue
        slug = re.sub(r"[^a-z0-9]+", "_", re.sub(r"^proj[_\- ]*", "", (p.get("id") or name).lower())).strip("_")[:28] or "project"
        pid = f"proj_{slug}"
        c = 2
        while pid in used_ids:
            pid = f"proj_{slug}_{c}"
            c += 1
        used_ids.add(pid)
        url = (p.get("url") or "").strip()
        if url and re.sub(r"^https?://(www\.)?", "", url.lower()).rstrip("/") not in resume_lower:
            url = ""
        projects.append({
            "id": pid,
            "name": name,
            "tagline": _strip_markdown(p.get("tagline", "")),
            "url": url,
            "date": _strip_markdown(p.get("date", "")),
            "tech_stack": [_strip_markdown(t) for t in p.get("tech_stack", []) if _strip_markdown(t)],
            "keywords": [_strip_markdown(k) for k in p.get("keywords", []) if _strip_markdown(k)],
            "bullets": [_strip_markdown(b) for b in p.get("bullets", []) if _strip_markdown(b)],
        })

    # 6. Project additions
    proj_by_id = {p.get("id", ""): p for p in existing_projects if p.get("id")}
    project_additions = []
    for add in raw_diff.get("project_additions", []):
        pid = (add.get("id") or "").strip()
        ex = proj_by_id.get(pid)
        if not ex:
            continue
        ex_bullets = list(ex.get("bullets", []))
        ex_tech = {_norm_key(t) for t in ex.get("tech_stack", [])}
        new_bullets = [
            _strip_markdown(b) for b in add.get("new_bullets", [])
            if _strip_markdown(b) and not _is_similar_bullet(b, ex_bullets)
        ]
        new_tech = [
            _strip_markdown(t) for t in add.get("new_tech_stack", [])
            if _strip_markdown(t) and _norm_key(t) not in ex_tech
        ]
        url = (add.get("url") or "").strip()
        if ex.get("url") or not url or re.sub(r"^https?://(www\.)?", "", url.lower()).rstrip("/") not in resume_lower:
            url = ""
        if new_bullets or new_tech or url:
            project_additions.append({
                "id": pid,
                "name": ex.get("name", ""),
                "new_bullets": new_bullets,
                "new_tech_stack": new_tech,
                "url": url,
            })

    # 7. Skills (dedup globally case-insensitively against master_data.skills)
    existing_skills = {
        _norm_key(s)
        for items in (current_master.get("skills") or {}).values()
        if isinstance(items, list)
        for s in items
    }
    skills = []
    seen_new_skills = set()
    for grp in raw_diff.get("skills", []):
        cat = _strip_markdown(grp.get("category", "")) or "Other"
        kept = []
        for s in grp.get("items", []):
            sc = _strip_markdown(s)
            sn = _norm_key(sc)
            if sc and sn and sn not in existing_skills and sn not in seen_new_skills:
                kept.append(sc)
                seen_new_skills.add(sn)
        if kept:
            skills.append({"category": cat, "items": kept})

    # 8. Leadership
    existing_lead_titles = set()
    for l in current_master.get("leadership", []):
        if isinstance(l, dict):
            existing_lead_titles.add(_norm_key(l.get("title", "")))
        else:
            existing_lead_titles.add(_norm_key(str(l)))
    leadership = []
    for l in raw_diff.get("leadership", []):
        title = _strip_markdown(l.get("title", ""))
        if not title:
            continue
        tn = _norm_key(title)
        if any(tn == et or (len(et) > 5 and (et in tn or tn in et)) for et in existing_lead_titles):
            continue
        leadership.append({
            "title": title,
            "organization": _strip_markdown(l.get("organization", "")),
            "description": _strip_markdown(l.get("description", "")),
        })

    # 9. Achievements & Certifications
    ex_ach = list(current_master.get("achievements", []))
    achievements = [
        _strip_markdown(a) for a in raw_diff.get("achievements", [])
        if _strip_markdown(a) and not _is_similar_bullet(a, ex_ach)
    ]
    ex_cert = list(current_master.get("certifications", []))
    certifications = [
        _strip_markdown(c) for c in raw_diff.get("certifications", [])
        if _strip_markdown(c) and not _is_similar_bullet(c, ex_cert)
    ]

    diff = {
        "contact_updates": contact_updates,
        "education": education,
        "experience": experience,
        "experience_additions": experience_additions,
        "projects": projects,
        "project_additions": project_additions,
        "skills": skills,
        "leadership": leadership,
        "achievements": achievements,
        "certifications": certifications,
        "notes": [_strip_markdown(n) for n in raw_diff.get("notes", []) if _strip_markdown(n)],
    }

    counts = {
        "contact_updates": len(contact_updates),
        "education": len(education),
        "experience": len(experience),
        "experience_additions": len(experience_additions),
        "projects": len(projects),
        "project_additions": len(project_additions),
        "skills": sum(len(g["items"]) for g in skills),
        "leadership": len(leadership),
        "achievements": len(achievements),
        "certifications": len(certifications),
    }
    counts["total"] = sum(counts.values())
    return diff, counts


def extract_missing_master_data(resume_text: str, current_master: dict) -> dict:
    """Compare uploaded resume text against master_data.json and return ONLY missing items."""
    text = (resume_text or "").strip()
    if len(text) < 20:
        raise ValueError("Uploaded file did not contain enough readable text.")

    prompt = f"""Compare the UPLOADED RESUME against the CURRENT MASTER BANK and return ONLY genuinely missing or new items.

CURRENT MASTER BANK (DO NOT DUPLICATE ANYTHING ALREADY HERE):
```json
{json.dumps(current_master, indent=2, ensure_ascii=False)}
```

UPLOADED RESUME TEXT:
\"\"\"
{text[:18000]}
\"\"\"

Instructions:
- Return ONLY new/missing facts not already covered in master_data.json.
- Ignore minor wording differences for bullets, roles, or projects already in master_data.json.
- Check EVERY individual skill in the uploaded resume: if a skill is NOT already in master_data.skills (case-insensitive), ALWAYS include it in `skills`.
- For existing roles/projects, leave them out unless there is a genuinely missing metric, bullet, URL, or tool.
- Never fabricate anything absent from the uploaded resume.
"""
    raw_diff, model_used = _call_gemini_structured(
        prompt=prompt,
        schema=MissingMasterDiff,
        system_instruction=DIFF_EXTRACTOR_INSTRUCTION,
        temperature=0.1,
    )
    diff, counts = _filter_missing_diff(raw_diff, current_master, text)
    return {"diff": diff, "summary_counts": counts, "model_used": model_used}


REFINE_INSTRUCTION = """You are a surgical resume editor applying ONE specific user tweak to an existing tailored resume JSON package.
STRICT RULES:
1. Edit ONLY what the user explicitly asked to change. Keep ALL other fields (other projects, other experience entries, skills, leadership, achievements, email, LinkedIn DM, headline, accent color) EXACTLY as they appear in current_tailored_json unless the user asks to change them.
2. NEVER invent companies, degrees, dates, job titles, tools, skills, or metrics that do not exist in master_data.json.
3. Only pick project IDs that exist in master_data.json -> projects[].id.
4. Keep **...** bolding around key metrics/outcomes (max 2-3 bold phrases per bullet), literal '%' (never "percent"), and currency prefixes (Rs., INR, $).
5. Output updated JSON ONLY — never output raw LaTeX commands.
6. Keep bullets crisp so the 2-column resume stays strictly 1 page.
"""


def refine_tailored_package(
    current_tailored: dict,
    user_instruction: str,
    master_data: dict,
    ats_keywords: Optional[List[str]] = None,
    compact: bool = False,
    use_brand_color: bool = True,
) -> dict:
    """Apply a surgical user instruction to an existing tailored JSON package via Gemini."""
    instruction = (user_instruction or "").strip()
    if not instruction:
        raise ValueError("Please enter a tweak instruction.")
    if not isinstance(current_tailored, dict) or not current_tailored:
        raise ValueError("No current tailored resume JSON provided.")

    prompt = f"""Apply this specific user edit to the current tailored resume JSON package.

USER INSTRUCTION:
\"\"\"
{instruction[:1000]}
\"\"\"

CURRENT TAILORED JSON (KEEP UNCHANGED FIELDS INTACT):
```json
{json.dumps(current_tailored, indent=2, ensure_ascii=False)}
```

MASTER CANDIDATE BANK (GROUND TRUTH — ZERO HALLUCINATION):
```json
{json.dumps(master_data, indent=2, ensure_ascii=False)}
```

Return the complete updated JSON matching the exact schema, changing ONLY what the user requested.
"""
    raw_refined, model_used = _call_gemini_structured(
        prompt=prompt,
        schema=TailoredPackage,
        system_instruction=REFINE_INSTRUCTION,
        temperature=0.15,
    )
    sanitized, hall_report = verify_and_sanitize_tailored(
        raw_refined, master_data, compact=compact
    )
    if not use_brand_color:
        sanitized["brand_accent_hex"] = DEFAULT_ACCENT_HEX

    ats = compute_ats_match(sanitized, master_data, ats_keywords or []) if ats_keywords else None
    return {
        "tailored": sanitized,
        "hallucination_report": hall_report,
        "ats": ats,
        "model_used": model_used,
    }


def deep_merge_master_diff(current_master: dict, approved_diff: dict) -> Tuple[dict, dict]:
    """Deep-merge approved diff items into master_data.json without deleting/overwriting verified fields."""
    import copy

    merged = copy.deepcopy(current_master)
    added = {
        "contact_updates": 0,
        "education": 0,
        "experience": 0,
        "experience_additions": 0,
        "projects": 0,
        "project_additions": 0,
        "skills": 0,
        "leadership": 0,
        "achievements": 0,
        "certifications": 0,
    }

    # Contact updates (only fill empty/placeholder fields)
    profile = merged.setdefault("profile", {})
    for upd in approved_diff.get("contact_updates", []):
        field = (upd.get("field") or "").strip().lower()
        val = _strip_markdown(upd.get("value", ""))
        if field and val and _is_placeholder(str(profile.get(field, "") or "")):
            profile[field] = val
            added["contact_updates"] += 1

    # Education
    edu_list = merged.setdefault("education", [])
    existing_edu = {(_norm_key(e.get("degree", "")), _norm_key(e.get("institution", ""))) for e in edu_list}
    for e in approved_diff.get("education", []):
        deg, inst = _strip_markdown(e.get("degree", "")), _strip_markdown(e.get("institution", ""))
        key = (_norm_key(deg), _norm_key(inst))
        if deg and inst and key not in existing_edu:
            edu_list.append({
                "degree": deg,
                "institution": inst,
                "dates": _strip_markdown(e.get("dates", "")),
                "location": _strip_markdown(e.get("location", "")),
                "details": _strip_markdown(e.get("details", "")),
            })
            existing_edu.add(key)
            added["education"] += 1

    # Experience (new)
    exp_list = merged.setdefault("experience", [])
    existing_exp_pairs = {(_norm_key(e.get("company", "")), _norm_key(e.get("role", ""))) for e in exp_list}
    for e in approved_diff.get("experience", []):
        role, comp = _strip_markdown(e.get("role", "")), _strip_markdown(e.get("company", ""))
        key = (_norm_key(comp), _norm_key(role))
        if (role or comp) and key not in existing_exp_pairs:
            exp_list.append({
                "role": role,
                "company": comp,
                "dates": _strip_markdown(e.get("dates", "")),
                "location": _strip_markdown(e.get("location", "")),
                "technologies": [_strip_markdown(t) for t in e.get("technologies", []) if _strip_markdown(t)],
                "bullets": [_strip_markdown(b) for b in e.get("bullets", []) if _strip_markdown(b)],
            })
            existing_exp_pairs.add(key)
            added["experience"] += 1

    # Experience additions
    for add in approved_diff.get("experience_additions", []):
        rc, rr = _norm_key(add.get("company", "")), _norm_key(add.get("role", ""))
        for ex in exp_list:
            ec, er = _norm_key(ex.get("company", "")), _norm_key(ex.get("role", ""))
            if (rc and ec and (rc == ec or rc in ec or ec in rc)) and (
                rr and er and (rr == er or rr in er or er in rr)
            ):
                changed = False
                ex_bullets = ex.setdefault("bullets", [])
                for b in add.get("new_bullets", []):
                    bc = _strip_markdown(b)
                    if bc and not _is_similar_bullet(bc, ex_bullets):
                        ex_bullets.append(bc)
                        changed = True
                ex_tech = ex.setdefault("technologies", [])
                tech_keys = {_norm_key(t) for t in ex_tech}
                for t in add.get("new_technologies", []):
                    tc = _strip_markdown(t)
                    if tc and _norm_key(tc) not in tech_keys:
                        ex_tech.append(tc)
                        tech_keys.add(_norm_key(tc))
                        changed = True
                if changed:
                    added["experience_additions"] += 1
                break

    # Projects (new)
    proj_list = merged.setdefault("projects", [])
    used_ids = {p.get("id", "") for p in proj_list if p.get("id")}
    existing_proj_names = {_norm_key(p.get("name", "")) for p in proj_list if p.get("name")}
    for p in approved_diff.get("projects", []):
        name = _strip_markdown(p.get("name", ""))
        if not name or _norm_key(name) in existing_proj_names:
            continue
        slug = re.sub(r"[^a-z0-9]+", "_", re.sub(r"^proj[_\- ]*", "", (p.get("id") or name).lower())).strip("_")[:28] or "project"
        pid = f"proj_{slug}"
        c = 2
        while pid in used_ids:
            pid = f"proj_{slug}_{c}"
            c += 1
        used_ids.add(pid)
        proj_list.append({
            "id": pid,
            "name": name,
            "tagline": _strip_markdown(p.get("tagline", "")),
            "url": (p.get("url") or "").strip(),
            "date": _strip_markdown(p.get("date", "")),
            "tech_stack": [_strip_markdown(t) for t in p.get("tech_stack", []) if _strip_markdown(t)],
            "keywords": [_strip_markdown(k) for k in p.get("keywords", []) if _strip_markdown(k)],
            "bullets": [_strip_markdown(b) for b in p.get("bullets", []) if _strip_markdown(b)],
        })
        existing_proj_names.add(_norm_key(name))
        added["projects"] += 1

    # Project additions
    proj_by_id = {p.get("id", ""): p for p in proj_list if p.get("id")}
    for add in approved_diff.get("project_additions", []):
        ex = proj_by_id.get((add.get("id") or "").strip())
        if not ex:
            continue
        changed = False
        ex_bullets = ex.setdefault("bullets", [])
        for b in add.get("new_bullets", []):
            bc = _strip_markdown(b)
            if bc and not _is_similar_bullet(bc, ex_bullets):
                ex_bullets.append(bc)
                changed = True
        ex_tech = ex.setdefault("tech_stack", [])
        tech_keys = {_norm_key(t) for t in ex_tech}
        for t in add.get("new_tech_stack", []):
            tc = _strip_markdown(t)
            if tc and _norm_key(tc) not in tech_keys:
                ex_tech.append(tc)
                tech_keys.add(_norm_key(tc))
                changed = True
        url = (add.get("url") or "").strip()
        if url and not ex.get("url"):
            ex["url"] = url
            changed = True
        if changed:
            added["project_additions"] += 1

    # Skills (global case-insensitive dedup)
    skills_dict = merged.setdefault("skills", {})
    cat_map = {_norm_key(k): k for k in skills_dict.keys()}
    global_skills = {
        _norm_key(s) for items in skills_dict.values() if isinstance(items, list) for s in items
    }
    for grp in approved_diff.get("skills", []):
        cat_raw = _strip_markdown(grp.get("category", "")) or "Other"
        target_cat = cat_map.get(_norm_key(cat_raw), cat_raw)
        cat_items = skills_dict.setdefault(target_cat, [])
        cat_map[_norm_key(target_cat)] = target_cat
        for s in grp.get("items", []):
            sc = _strip_markdown(s)
            sn = _norm_key(sc)
            if sc and sn not in global_skills:
                cat_items.append(sc)
                global_skills.add(sn)
                added["skills"] += 1

    # Leadership
    lead_list = merged.setdefault("leadership", [])
    existing_lead = {
        _norm_key(l.get("title", "") if isinstance(l, dict) else str(l)) for l in lead_list
    }
    for l in approved_diff.get("leadership", []):
        title = _strip_markdown(l.get("title", "")) if isinstance(l, dict) else _strip_markdown(str(l))
        if not title or _norm_key(title) in existing_lead:
            continue
        lead_list.append({
            "title": title,
            "organization": _strip_markdown(l.get("organization", "")) if isinstance(l, dict) else "",
            "description": _strip_markdown(l.get("description", "")) if isinstance(l, dict) else "",
        })
        existing_lead.add(_norm_key(title))
        added["leadership"] += 1

    # Achievements & Certifications
    ach_list = merged.setdefault("achievements", [])
    for a in approved_diff.get("achievements", []):
        ac = _strip_markdown(str(a))
        if ac and not _is_similar_bullet(ac, ach_list):
            ach_list.append(ac)
            added["achievements"] += 1

    cert_list = merged.setdefault("certifications", [])
    for c in approved_diff.get("certifications", []):
        cc = _strip_markdown(str(c))
        if cc and not _is_similar_bullet(cc, cert_list):
            cert_list.append(cc)
            added["certifications"] += 1

    return merged, added
