import os
import streamlit as st
from dotenv import load_dotenv
from ingestion.pipeline import UnifiedIngestionPipeline
from pipelines.indexing import MultiIndexEngine
from pipelines.query_engine import EnterpriseQueryEngine

load_dotenv()

st.set_page_config(page_title="Enterprise Multi-Source RAG", layout="wide")

st.title("🧠 Advanced Enterprise Knowledge Base (Multi-Source RAG)")

# Sidebar Configuration
with st.sidebar:
    st.header("📥 Multi-Source Data Ingestion")
    uploaded_pdf = st.file_uploader("Upload Enterprise PDF", type=["pdf"])
    uploaded_csv = st.file_uploader("Upload CSV Dataset", type=["csv"])
    web_url = st.text_input("Enterprise Web Documentation URL")
    
    process_btn = st.button("🚀 Process & Index Knowledge Base")

# Initialize Session State
if "query_engine" not in st.session_state:
    st.session_state.query_engine = None

if process_btn:
    pdf_path = None
    csv_path = None

    os.makedirs("data", exist_ok=True)

    if uploaded_pdf:
        pdf_path = os.path.join("data", uploaded_pdf.name)
        with open(pdf_path, "wb") as f:
            f.write(uploaded_pdf.getbuffer())

    if uploaded_csv:
        csv_path = os.path.join("data", uploaded_csv.name)
        with open(csv_path, "wb") as f:
            f.write(uploaded_csv.getbuffer())

    with st.spinner("Ingesting sources & constructing multi-index layers..."):
        pipeline = UnifiedIngestionPipeline(
            pdf_path=pdf_path,
            csv_path=csv_path,
            web_url=web_url if web_url else None
        )
        docs = pipeline.run()

        if not docs:
            st.error("⚠️ No readable documents found! Please upload a valid CSV or text-based PDF.")
        else:
            indexer = MultiIndexEngine(docs)
            vector_index = indexer.build_vector_index()
            st.session_state.query_engine = EnterpriseQueryEngine(vector_index)
            st.success("✅ Multi-Source Knowledge Base successfully indexed!")

# Main User Query Interface
st.subheader("💬 Ask Your Enterprise Knowledge Base")
user_query = st.text_input("Enter your natural-language question:")

if user_query:
    if not st.session_state.query_engine:
        st.warning("Please click 'Process & Index Knowledge Base' in the sidebar first.")
    else:
        with st.spinner("Retrieving context & generating response..."):
            result = st.session_state.query_engine.query(user_query)

            if isinstance(result, dict):
                if result.get("answer"):
                    st.markdown("### 🤖 Generated Response")
                    st.info(result.get("answer"))

                citations = result.get("citations", [])
                st.markdown("### 🎯 Relevant Retrieved Contexts & Citations")
                for idx, res in enumerate(citations, 1):
                    with st.expander(f"📌 Citation {idx} | Source: {res.get('source_type', 'Unknown')} ({res.get('file_name', 'N/A')})"):
                        extracted_text = str(res.get("text", "")).strip()
                        if extracted_text:
                            st.write(extracted_text)
                        else:
                            st.warning("⚠️ Extracted text chunk is empty. The PDF might be a scanned image.")
                        st.caption(f"Semantic Relevance Score: {res.get('score', 0.0):.4f}")
            else:
                st.markdown("### 🎯 Relevant Retrieved Contexts & Citations")
                for idx, res in enumerate(result, 1):
                    with st.expander(f"📌 Citation {idx} | Source: {res.get('source_type', 'Unknown')} ({res.get('file_name', 'N/A')})"):
                        extracted_text = str(res.get("text", "")).strip()
                        if extracted_text:
                            st.write(extracted_text)
                        else:
                            st.warning("⚠️ Extracted text chunk is empty.")
                        st.caption(f"Semantic Relevance Score: {res.get('score', 0.0):.4f}")
