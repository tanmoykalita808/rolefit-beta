# RoleFit — Personal AI Resume Tailor & Outreach Assistant (v1)

A lightweight local Flask web app that takes a company website URL and recruiter details, scrapes context via [Jina Reader](https://r.jina.ai/), uses the Google Gemini API (`gemini-3.5-flash-lite`) to tailor a 1-page LaTeX resume from your locked `data/master_data.json`, validates 1-page length with `pypdf`, generates a personalized cold email + LinkedIn DM, and safely prepares outreach (**Gmail Drafts only** — never auto-sends) plus 1-click LinkedIn copy/open.

## Quick Setup

1. **Create a virtual environment and install dependencies**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure environment variables**
   ```powershell
   Copy-Item .env.example .env
   ```
   Add your `GEMINI_API_KEY` (get one from [Google AI Studio](https://aistudio.google.com/)).

3. **Install Tectonic (for LaTeX → PDF compilation)**
   - Download `tectonic-*-x86_64-pc-windows-msvc.zip` from [tectonic-typesetting releases](https://github.com/tectonic-typesetting/tectonic/releases), extract `tectonic.exe`, and add its folder to `PATH` (or set `TECTONIC_BIN` in `.env` to the full path of `tectonic.exe`).
   - Note: Even without Tectonic installed, the app still generates and lets you download the tailored `.tex` file.

4. **Edit your master resume bank**
   Update `data/master_data.json` (either directly or inside the **Master Bank** tab of the UI) with your real profile, education, experience, 6 projects, and skills.

5. **Optional: Enable Gmail Drafts (Draft-Only)**
   - In Google Cloud Console, enable the **Gmail API**.
   - Create an **OAuth 2.0 Client ID** (Application type: **Desktop app**) and download the JSON file.
   - Save it as `credentials.json` in the project root.
   - In the app header, click **Connect Gmail** to run the local OAuth consent once (`token.json` is cached locally and gitignored).
   - Safety guarantee: `services/gmail_service.py` strictly calls `users().drafts().create(...)` and never sends emails.

6. **Run the app**
   ```powershell
   python app.py
   ```
   Open [http://127.0.0.1:5000](http://127.0.0.1:5000).

## Project Structure
```text
├── app.py                  # Flask routes & UI
├── config.py               # Env & path config
├── services/
│   ├── scraper.py          # Fetches company text via r.jina.ai
│   ├── ai_tailor.py        # Gemini API structured JSON output
│   ├── resume_builder.py   # Jinja2 rendering, LaTeX escaping, tectonic compile, 1-page check
│   ├── gmail_service.py    # Creates Gmail Draft with PDF attachment (never auto-sends)
│   └── db.py               # SQLite logging (outreach.db)
├── data/
│   └── master_data.json    # Master bank of locked info + 6 projects + all skills
├── templates/
│   ├── index.html          # Single-page dashboard UI
│   └── resume_classic.tex  # Jinja2-enabled 1-page LaTeX template
├── output/                 # Generated .tex and .pdf files
├── requirements.txt
└── .env.example
```
