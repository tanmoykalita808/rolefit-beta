FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOSTED_MODE=true \
    HOSTED_OUTPUT_ROOT=/tmp/rolefit_out \
    XDG_CACHE_HOME=/opt/tectonic-cache \
    TECTONIC_BIN=/usr/local/bin/tectonic

# Install runtime deps & Tectonic static Linux x86_64 binary
RUN apt-get update && apt-get install -y --no-install-recommends \
      curl \
      ca-certificates \
      fontconfig \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL "https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%400.17.0/tectonic-0.17.0-x86_64-unknown-linux-musl.tar.gz" \
       | tar -xz -C /usr/local/bin tectonic \
    && chmod +x /usr/local/bin/tectonic \
    && tectonic --version

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only app code & sample data (never copy personal .env, credentials, DB, or master_data.json)
COPY app.py config.py ./
COPY services/ ./services/
COPY templates/ ./templates/
COPY data/master_data.sample.json ./data/master_data.sample.json

# Non-root user (UID 1000) with writable output & baked Tectonic cache dir
RUN useradd -m -u 1000 user \
    && mkdir -p /tmp/rolefit_out /opt/tectonic-cache /app/output \
    && chown -R user:user /app /tmp/rolefit_out /opt/tectonic-cache

USER user

# Warm up Tectonic package cache during build (both templates) so first user compile is fast
# and safe within Render's 512 MB free-tier memory limit.
RUN TECTONIC_TIMEOUT=300 python -c "import json, tempfile; from pathlib import Path; import config; from services import resume_builder; sample = json.loads(config.SAMPLE_MASTER_DATA_PATH.read_text(encoding='utf-8')); tailored = {'company_name': 'Warmup', 'role_focus': 'Software Engineer', 'headline': sample['profile'].get('headline', ''), 'brand_accent_hex': '1E5AA8', 'tailored_summary': sample['profile'].get('default_summary', ''), 'selected_project_ids': [p['id'] for p in sample['projects']], 'tailored_projects': [], 'skill_categories': [], 'experience_overrides': []}; td = Path(tempfile.mkdtemp()); [resume_builder.render_tex(resume_builder.build_resume_context(sample, tailored), td / f'w_{t}.tex', template_name=t) and None for t in ('resume_ats.tex', 'resume_classic.tex')]; results = [resume_builder.compile_tex_to_pdf(td / f'w_{t}.tex', td) for t in ('resume_ats.tex', 'resume_classic.tex')]; import shutil; shutil.rmtree(td, ignore_errors=True); assert all(r['compiled'] for r in results), results; print('[WARMUP OK]', [(t, r['page_count']) for t, r in zip(('resume_ats.tex', 'resume_classic.tex'), results)])"

EXPOSE 7860

# Memory-safe Gunicorn (1 worker, 2 threads) binding Render's dynamic $PORT (default 7860)
CMD ["sh", "-c", "gunicorn -b 0.0.0.0:${PORT:-7860} --workers 1 --threads 2 --timeout 180 app:app"]
