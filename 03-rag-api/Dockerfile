FROM python:3.11-slim

WORKDIR /srv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DATA_DIR=/srv/data

# CPU-only torch keeps the image a lot smaller than the default CUDA build
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY 03-rag-api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# download the embedding and reranking models at build time, not on the first request
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

COPY data ./data
COPY 03-rag-api/app ./app
COPY 03-rag-api/eval ./eval
COPY 03-rag-api/ingest.py .

EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
