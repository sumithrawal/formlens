# FormLens API image. Built and pushed to ghcr.io by .github/workflows/cd.yml on every push to main.
FROM python:3.12-slim

# Tesseract is Stage 1's OCR engine; libzbar is pyzbar's QR fallback (libzbar0t64 on Debian trixie, libzbar0 before);
# curl is only for the container health check.
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr curl \
 && (apt-get install -y --no-install-recommends libzbar0t64 || apt-get install -y --no-install-recommends libzbar0) \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# Dependencies first: this layer is reused until a requirements/constraints file changes.
COPY requirements-api.txt constraints.txt requirements-torch.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt -c constraints.txt
# Photo-type classifier (app/routing/photo_type.py): CPU-only torch + torchvision, pinned, own index.
# The model files are not in the image: mount them at /app/models/photo_type (PHOTO_TYPE_DIR).
RUN pip install --no-cache-dir -r requirements-torch.txt

# The app, plus the migrations and migrate script so deploy.sh can run them from this image.
COPY app/ app/
COPY db/ db/
COPY scripts/__init__.py scripts/migrate.py scripts/

# Never run as root inside the container.
RUN useradd --create-home --uid 10001 formlens && mkdir -p uploads && chown formlens uploads
USER formlens

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/health || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
