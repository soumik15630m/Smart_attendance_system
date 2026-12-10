FROM python:3.11-slim

WORKDIR /app

# Native deps for OpenCV + PostgreSQL wheels.
# apt-get upgrade pulls in patched util-linux (CVE-2026-53612/53613/53614/53615).
RUN apt-get update && apt-get upgrade -y && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libpq-dev \
    build-essential \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# setuptools/wheel pinned to patched versions (CVE-2025-47273, CVE-2026-24049).
# A vulnerable setuptools 70.3.0 still shows up in the Trivy scan even after
# upgrading the active site-packages copy -- it's a vendored wheel bundled
# with the image (e.g. ensurepip's _bundled dir) that's never imported at
# runtime. Find and remove it wherever it actually lives, printing matches
# for visibility in the build log.
RUN pip install --upgrade pip "setuptools>=78.1.1" "wheel>=0.46.2" && \
    pip install --no-cache-dir -r requirements.txt && \
    find / -xdev \( -iname "*setuptools*70.3.0*" -o -path "*/ensurepip/_bundled/*" \) \
        -print -delete 2>/dev/null; true

COPY . .

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
