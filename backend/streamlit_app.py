
import streamlit as st
from PyPDF2 import PdfReader

from chunking import chunk_text
from embedding_service import generate_embedding
from vector_store import store_embeddings, search_embeddings

from rag_service import (
    generate_answer,
    recommend_products
)

st.set_page_config(
    page_title="E-Commerce AI Assistant",
    page_icon="🛒",
    layout="wide"
)

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False

if "document_filename" not in st.session_state:
    st.session_state.document_filename = None

if "answer" not in st.session_state:
    st.session_state.answer = None

st.title("🛒 E-Commerce AI Assistant")

st.write(
    "AI-powered product search, questions and recommendations "
    "using RAG and Gemini."
)

st.divider()

st.sidebar.title("📄 Product Catalog")

st.sidebar.write(
    "Upload your product catalog PDF to build the AI knowledge base."
)

uploaded_file = st.sidebar.file_uploader(
    "Upload Product PDF",
    type=["pdf"]
)

if uploaded_file:
    st.sidebar.success(f"Selected: {uploaded_file.name}")

    if st.sidebar.button("⚙️ Process Document", use_container_width=True):
        try:
            with st.spinner("Processing product catalog..."):
                reader = PdfReader(uploaded_file)
                text = ""

                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text

                chunks = chunk_text(text)

                if not chunks:
                    st.sidebar.error("No readable text found in this PDF.")
                else:
                    embeddings = [
                        generate_embedding(chunk)
                        for chunk in chunks
                    ]

                    store_embeddings(chunks, embeddings)

                    st.session_state.document_uploaded = True
                    st.session_state.document_filename = uploaded_file.name

                    st.sidebar.success("✅ Document processed successfully!")

        except Exception as e:
            st.sidebar.error(f"❌ Error: {str(e)}")

if st.session_state.document_uploaded:
    st.sidebar.divider()
    st.sidebar.success("🟢 Knowledge Base Ready")
    st.sidebar.info(f"📄 {st.session_state.document_filename}")

if not st.session_state.document_uploaded:
    st.info(
        "👈 Upload and process a product catalog PDF "
        "from the sidebar to start."
    )

    st.markdown("""
    ### What you can do

    💬 **Ask AI**  
    Ask questions about products in your catalog.

    🛍️ **Get Recommendations**  
    Describe your requirement and get suitable products.

    🔎 **RAG Search**  
    Answers use information retrieved from your uploaded catalog.
    """)

else:
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.header("💬 Ask AI")
        st.caption("Ask anything about the products in your catalog.")

        question = st.text_input(
            "Your question",
            placeholder="Which laptop is best for programming?"
        )

        if st.button("🤖 Ask AI", use_container_width=True):
            if question.strip():
                try:
                    with st.spinner("Searching catalog and generating answer..."):
                        question_embedding = generate_embedding(question)

                        results = search_embeddings(
                            question_embedding,
                            top_k=3
                        )

                        documents = (
                            results.get("documents", [[]])[0]
                            if results else []
                        )

                        context = "\n\n".join(documents)
                        answer = generate_answer(question, context)

                        st.session_state.answer = answer

                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
            else:
                st.warning("Please enter a question.")

        if st.session_state.answer:
            st.divider()
            st.subheader("🤖 AI Answer")
            st.success(st.session_state.answer)

    with col2:
        st.header("🛍️ Product Recommendations")

        requirement = st.text_area(
            "What are you looking for?",
            placeholder="Laptop under ₹60,000 for programming"
        )

        if st.button("✨ Recommend Products"):
            if requirement.strip():
                try:
                    with st.spinner("Finding the best products for you..."):
                        recommendation = recommend_products(requirement)

                    st.subheader("✨ Recommendations")
                    st.info(recommendation)

                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
            else:
                st.warning("Please enter your product requirement.")

st.divider()

st.caption(
    "E-Commerce AI Assistant • GenAI + RAG + ChromaDB + Streamlit"
)
