# Hugging Face Spaces (Docker SDK) serves the app on port 7860.
FROM python:3.11-slim

RUN useradd -m -u 1000 user
WORKDIR /home/user/app
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface PYTHONUNBUFFERED=1

COPY --chown=user requirements.txt .
# CPU-only PyTorch keeps the image small (the default wheel bundles GPU libraries).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
USER user

# Download the embedding model at build time so the first request is fast.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

EXPOSE 7860
# APP=ui (default) -> Streamlit app, APP=api -> REST API (docs at /docs)
ENV APP=ui PORT=7860
CMD ["sh", "start.sh"]
