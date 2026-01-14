import streamlit as st
import os
from ingest import load_and_split_documents, create_index
from query import load_index  # keep this one

# ──────────────────────────────────────────────────────────────
#   HEAVY MODEL LOADING – DO THIS ONLY ONCE
# ──────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading LLM model... (first time takes ~1–3 min)")
def get_qa_chain_cached():
    from query import get_qa_chain  # import here → avoids import-time torch init
    try:
        vector_store = load_index()
        chain = get_qa_chain(vector_store)
        return chain
    except Exception as e:
        st.error(f"Failed to initialize model / index: {str(e)}")
        return None

# ──────────────────────────────────────────────────────────────
#   Rest of your app
# ──────────────────────────────────────────────────────────────

st.title("RAG Document Q&A System")

# Sidebar: Ingestion & Upload
with st.sidebar:
    st.header("Manage Documents")
    
    uploaded_file = st.file_uploader("Upload a PDF", type="pdf")
    if uploaded_file:
        os.makedirs("data", exist_ok=True)
        file_path = f"data/{uploaded_file.name}"
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success(f"Uploaded: {uploaded_file.name}")
        
        if st.button("Ingest / Update Index"):
            with st.spinner("Ingesting documents..."):
                chunks = load_and_split_documents()
                create_index(chunks)
                st.success("Index updated!")
                # Optional: force reload chain after ingest
                if "qa_chain" in st.session_state:
                    del st.session_state.qa_chain
                st.rerun()

# Main area
st.header("Ask a Question")

# Get (or initialize) the chain lazily
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = get_qa_chain_cached()

qa_chain = st.session_state.qa_chain

query = st.text_input("Your question:")

if st.button("Get Answer") and query:
    if qa_chain is None:
        st.error("Model / index failed to load. Try restarting the app.")
    else:
        with st.spinner("Thinking... (local model can take 5–30 seconds)"):
            try:
                result = qa_chain.invoke({"query": query})
                
                st.subheader("Answer")
                st.markdown(result["result"])
                
                st.subheader("Sources")
                for i, doc in enumerate(result.get("source_documents", [])):
                    source = doc.metadata.get('source', 'unknown file')
                    text = doc.page_content.strip()[:350] + "..." 
                    st.caption(f"**Source {i+1}** – {source}")
                    st.text(text)
            except Exception as e:
                st.error(f"Query failed: {str(e)}")