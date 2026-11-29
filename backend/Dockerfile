# Backend image: Flask + FAISS + Hotel-Policy embedding model
FROM python:3.13.15-slim

WORKDIR /app
COPY . .

# CPU-only PyTorch keeps the image much smaller than the CUDA build
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Download the embedding model at build time so start-up needs no internet
ENV HF_HOME=/app/huggingface
RUN python -c "from langchain_huggingface import HuggingFaceEmbeddings; \
HuggingFaceEmbeddings(model_name='HarishMaths/Hotel-Policy-Embedding', \
model_kwargs={'device': 'cpu'}, encode_kwargs={'normalize_embeddings': True})"
ENV TRANSFORMERS_OFFLINE=1 \
    HF_HUB_OFFLINE=1

EXPOSE 7860
# One gunicorn worker (the model is held in memory), generous timeout for LLM calls
CMD ["gunicorn", "-w", "1", "--timeout", "180", "-b", "0.0.0.0:7860", "app:rag_api"]
