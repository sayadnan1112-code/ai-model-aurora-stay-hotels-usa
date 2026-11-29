# AuroraStay Policy Assistant (RAG POC)

Internal Q&A tool for AuroraStay Hotels staff. Answers come only from the four policy PDFs and
are shown with their supporting passages.

## Run in GitHub Codespaces

1. Add Codespaces secrets `OPENAI_API_KEY` and `OPENAI_API_BASE` for this repository.
2. Open a Codespace on this repository and run:

```bash
# Backend (Flask, port 7860)
cd backend
docker build -t aurora-backend .
docker run -d --network host -e OPENAI_API_KEY -e OPENAI_API_BASE aurora-backend

# Frontend (Streamlit, port 8501)
cd ../frontend
docker build -t aurora-frontend .
docker run -d --network host aurora-frontend
```

3. In the Ports tab set ports 7860 and 8501 to Public and open the 8501 URL.

## API

| Endpoint | Body |
|---|---|
| POST /v1/relevant_chunks | {"query": "...", "k": 4} |
| POST /v1/answer | {"query": "...", "k": 4, "temperature": 0, "top_p": 1, "max_tokens": 400} |
| POST /v1/answer_with_relevant_chunks | same as /v1/answer |
