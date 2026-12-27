"""Gmail API integration strictly limited to creating Drafts (never auto-sends)."""

from __future__ import annotations

import base64
import mimetypes
from email.message import EmailMessage
from pathlib import Path
from typing import Optional

import config


def _load_credentials(interactive: bool = False):
    """Load cached OAuth credentials, refresh if expired, or run local flow if requested."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    creds = None
    token_path = config.GMAIL_TOKEN_FILE
    creds_path = config.GMAIL_CREDENTIALS_FILE

    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), config.GMAIL_SCOPES)

    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            token_path.write_text(creds.to_json(), encoding="utf-8")
        except Exception:
            creds = None

    if (not creds or not creds.valid) and interactive:
        if not creds_path.exists():
            raise FileNotFoundError(
                f"Gmail OAuth credentials file not found at {creds_path}. "
                "Download Desktop App OAuth client JSON from Google Cloud Console and save it as credentials.json."
            )
        from google_auth_oauthlib.flow import InstalledAppFlow

        flow = InstalledAppFlow.from_client_secrets_file(str(creds_path), config.GMAIL_SCOPES)
        creds = flow.run_local_server(port=0)
        token_path.write_text(creds.to_json(), encoding="utf-8")

    return creds


def get_gmail_status() -> dict:
    """Return non-interactive Gmail readiness status for the UI."""
    creds_exists = config.GMAIL_CREDENTIALS_FILE.exists()
    token_exists = config.GMAIL_TOKEN_FILE.exists()
    authorized = False
    error = None

    if token_exists:
        try:
            creds = _load_credentials(interactive=False)
            authorized = bool(creds and creds.valid)
        except Exception as exc:
            error = str(exc)

    return {
        "credentials_file_exists": creds_exists,
        "credentials_path": str(config.GMAIL_CREDENTIALS_FILE),
        "token_file_exists": token_exists,
        "authorized": authorized,
        "draft_only": True,
        "error": error,
    }


def authorize_gmail() -> dict:
    """Run interactive OAuth flow to create token.json for Gmail Draft creation."""
    try:
        creds = _load_credentials(interactive=True)
        if creds and creds.valid:
            return {"ok": True, "message": "Gmail connected (Drafts only).", "error": None}
        return {"ok": False, "message": None, "error": "Authorization did not produce valid credentials."}
    except Exception as exc:
        return {"ok": False, "message": None, "error": str(exc)}


def create_draft(
    to_email: str,
    subject: str,
    body: str,
    attachment_path: Optional[Path] = None,
) -> dict:
    """Create a Gmail Draft with optional PDF attachment. NEVER sends the email."""
    to_addr = (to_email or "").strip()
    if not to_addr:
        return {"ok": False, "draft_id": None, "draft_url": None, "error": "Recruiter email address is required."}
    if not (subject or "").strip():
        return {"ok": False, "draft_id": None, "draft_url": None, "error": "Email subject is required."}
    if not (body or "").strip():
        return {"ok": False, "draft_id": None, "draft_url": None, "error": "Email body is required."}

    try:
        creds = _load_credentials(interactive=False)
        if not creds or not creds.valid:
            if not config.GMAIL_CREDENTIALS_FILE.exists():
                return {
                    "ok": False,
                    "draft_id": None,
                    "draft_url": None,
                    "error": (
                        "Gmail is not configured yet. Place your Google Cloud Desktop OAuth "
                        f"file at {config.GMAIL_CREDENTIALS_FILE.name} and click Connect Gmail."
                    ),
                }
            return {
                "ok": False,
                "draft_id": None,
                "draft_url": None,
                "error": "Gmail is not authorized yet. Click Connect Gmail in the top bar first.",
            }

        from googleapiclient.discovery import build

        service = build("gmail", "v1", credentials=creds, cache_discovery=False)

        msg = EmailMessage()
        msg["To"] = to_addr
        msg["Subject"] = subject.strip()
        msg.set_content(body.strip())

        attached_name = None
        if attachment_path and Path(attachment_path).exists():
            path = Path(attachment_path)
            mime_type, _ = mimetypes.guess_type(str(path))
            maintype, subtype = (mime_type or "application/pdf").split("/", 1)
            msg.add_attachment(
                path.read_bytes(),
                maintype=maintype,
                subtype=subtype,
                filename=path.name,
            )
            attached_name = path.name

        raw_message = base64.urlsafe_b64encode(msg.as_bytes()).decode("utf-8")

        # SAFETY: Drafts only. This codebase intentionally never calls drafts().send() or messages().send().
        draft = (
            service.users()
            .drafts()
            .create(userId="me", body={"message": {"raw": raw_message}})
            .execute()
        )
        draft_id = draft.get("id")
        return {
            "ok": True,
            "draft_id": draft_id,
            "draft_url": "https://mail.google.com/mail/u/0/#drafts",
            "attached_file": attached_name,
            "error": None,
        }
    except Exception as exc:
        return {"ok": False, "draft_id": None, "draft_url": None, "error": f"Failed to create Gmail draft: {exc}"}
