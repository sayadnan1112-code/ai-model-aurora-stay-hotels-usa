# Core RAG logic for the AuroraStay backend (same logic as evaluated in the notebook)
import os
from langchain_openai import ChatOpenAI

FALLBACK = ("The AuroraStay policy documents provided do not contain enough information to answer this. "
            "Please check the live property profile or escalate to the manager on duty.")


def format_chunk(doc):
    # Render a retrieved chunk with its source information
    m = doc.metadata
    return (f"Source: {m.get('document')} | Section: {m.get('section')} | Chunk {m.get('chunk_id')}\n"
            f"Content:\n{doc.page_content}")


def retrieve_with_scores(query, k=5, vectorstore=None):
    # Return (formatted chunks, source list with distance scores; lower distance = closer match)
    results = vectorstore.similarity_search_with_score(query, k=k)
    # Drop weak matches beyond the closest two (same rule as in the notebook)
    results = [(d, s) for i, (d, s) in enumerate(results) if i < 2 or s <= 1.0]
    chunks = [format_chunk(doc) for doc, _ in results]
    sources = [{"document": doc.metadata.get("document"),
                "section": doc.metadata.get("section"),
                "chunk_id": doc.metadata.get("chunk_id"),
                "distance": round(float(score), 4)} for doc, score in results]
    return chunks, sources


def retrieve(query, k=5, vectorstore=None):
    # Return only the formatted chunks
    return retrieve_with_scores(query, k, vectorstore)[0]


def build_prompt(query, retrieved_chunks):
    # Short grounded prompt: answer in 2-3 bullets plus a source line
    context = "\n\n---\n\n".join(retrieved_chunks)
    return f'''Answer the AuroraStay staff question below using ONLY these policy excerpts.

{context}

Question: {query}

Guidelines: use the figures for the hotel named in the question; keep any conditions
(availability, approval, tax, "the confirmation controls"); never add facts that are not in the excerpts.
If the excerpts do not answer the question, write exactly: {FALLBACK}
Reply in 2-3 short bullet points, then a final line "Source: <document name(s)>".'''


def rag(query, k=5, model_name="gpt-4o-mini", temperature=0.0, top_p=0.95,
        max_tokens=450, vectorstore=None):
    # Retrieve, then generate. Returns (answer, chunks, sources)
    model = ChatOpenAI(
        model=model_name, temperature=temperature, top_p=top_p, max_tokens=max_tokens,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_api_base=os.getenv("OPENAI_API_BASE"),
    )
    chunks, sources = retrieve_with_scores(query, k, vectorstore)
    answer = model.invoke(build_prompt(query, chunks)).content
    return answer, chunks, sources
