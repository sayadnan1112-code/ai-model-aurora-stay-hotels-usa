# Flask REST API for the AuroraStay policy assistant
from flask import Flask, request, jsonify
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from rag_utils import retrieve, rag

EMBED_MODEL = "HarishMaths/Hotel-Policy-Embedding"
INDEX_PATH = "faiss_index"

rag_api = Flask("AuroraStay RAG API")

# Load the embedding model and FAISS index once at start-up (not per request)
embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
# allow_dangerous_deserialization is safe here: we load the index we built ourselves
vectorstore = FAISS.load_local(INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
print(f"FAISS index loaded with {vectorstore.index.ntotal} vectors")


def read_request():
    # Parse and validate the JSON body; returns (params, error_response)
    data = request.get_json(silent=True) or {}
    query = str(data.get("query", "")).strip()
    if not query:
        return None, (jsonify({"error": "Field 'query' is required."}), 400)
    params = {
        "query": query,
        "k": int(data.get("k", 5)),
        "model_name": data.get("model_name", "gpt-4o-mini"),
        "temperature": float(data.get("temperature", 0.0)),
        "top_p": float(data.get("top_p", 0.95)),
        "max_tokens": int(data.get("max_tokens", 450)),
    }
    return params, None


@rag_api.get("/")
def home():
    # Health check
    return "AuroraStay RAG API is running."


@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    # Return only the top-k retrieved chunks
    p, err = read_request()
    if err:
        return err
    chunks = retrieve(p["query"], k=p["k"], vectorstore=vectorstore)
    return jsonify({"query": p["query"], "k": p["k"], "relevant_chunks": chunks})


@rag_api.post("/v1/answer")
def answer_only():
    # Return only the generated answer
    p, err = read_request()
    if err:
        return err
    answer, _, _ = rag(vectorstore=vectorstore, **p)
    return jsonify({"query": p["query"], "answer": answer})


@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    # Return the answer plus the supporting chunks and a compact source list
    p, err = read_request()
    if err:
        return err
    answer, chunks, sources = rag(vectorstore=vectorstore, **p)
    return jsonify({**p, "answer": answer, "relevant_chunks": chunks, "sources": sources})


if __name__ == "__main__":
    rag_api.run(host="0.0.0.0", port=7860)
