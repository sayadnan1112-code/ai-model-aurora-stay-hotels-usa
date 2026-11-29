# Streamlit UI for AuroraStay staff: ask a policy question, see the answer and its sources
import os
import requests
import streamlit as st

# Backend address; override with the BACKEND_URL environment variable if needed
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:7860")

st.set_page_config(page_title="AuroraStay Policy Lookup", page_icon="📘", layout="wide")

# ---------- Sidebar: retrieval and generation settings ----------
with st.sidebar:
    st.header("Settings")
    k = st.slider("Chunks to retrieve (k)", 1, 10, 5)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1)
    top_p = st.slider("Top-p", 0.1, 1.0, 0.95, 0.05)
    max_tokens = st.slider("Max answer tokens", 128, 1024, 450, 64)
    show_sources = st.toggle("Show supporting sources", value=True)
    st.caption("Internal POC. Verify answers against the sources before quoting a guest.")

# ---------- Main area ----------
st.title("📘 AuroraStay Policy Lookup")
st.write("Ask about bookings, cancellations, refunds, charges, rooms, pets, parking, "
         "accessibility or guest conduct.")

examples = [
    "",
    "What time is check-in and check-out at ASH-CHI Loop?",
    "Can a guest with a service dog be charged a pet fee?",
    "How much is parking at ASH-MIA Brickell?",
    "A flexible booking was canceled after 6 PM the day before. What is charged?",
]
picked = st.selectbox("Example questions (optional)", examples)
query = st.text_area("Your question", value=picked, height=90,
                     placeholder="e.g., Is breakfast included at ASH-SEA Pike?")

if st.button("Get answer", type="primary"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        endpoint = "/v1/answer_with_relevant_chunks" if show_sources else "/v1/answer"
        payload = {"query": query, "k": k, "temperature": temperature,
                   "top_p": top_p, "max_tokens": max_tokens}
        try:
            with st.spinner("Searching the policies and drafting an answer..."):
                resp = requests.post(f"{BACKEND_URL}{endpoint}", json=payload, timeout=180)
            if resp.status_code != 200:
                st.error(f"The API returned status {resp.status_code}: {resp.text[:300]}")
            else:
                result = resp.json()
                st.subheader("Answer")
                st.markdown(result["answer"])
                if show_sources:
                    st.subheader("Supporting sources")
                    for src, chunk in zip(result.get("sources", []), result.get("relevant_chunks", [])):
                        label = f"{src['document']} | {src['section']} (distance {src['distance']})"
                        with st.expander(label):
                            st.text(chunk)
        except requests.exceptions.RequestException as exc:
            st.error(f"Could not reach the backend at {BACKEND_URL}. Is it running? ({exc})")
