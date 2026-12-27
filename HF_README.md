---
title: RoleFit Beta
emoji: "\U0001F4C4"
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# RoleFit Beta (BYOK)

A stateless hosted beta of **RoleFit** — AI Resume Tailor & Outreach Assistant.

- **Bring Your Own Key (BYOK):** Enter your free [Google AI Studio Gemini API key](https://aistudio.google.com/apikey) in the top banner. It is stored only in your browser's `localStorage` and forwarded via `X-Gemini-API-Key` per request.
- **Private Browser Storage:** Your Master Bank and application history live strictly inside your own browser (`localStorage`). Nothing is stored in a server database.
- **Isolated PDF Compilation:** Every generated `.tex` and `.pdf` is compiled inside a unique per-request UUID folder under `/tmp/rolefit_out/` so simultaneous users never collide.
- **Outreach Safety:** Gmail OAuth is disabled in Hosted Beta Mode — use **Copy Email & Download PDF** and **Copy & Open LinkedIn** directly.
