import os
from typing import List
from pathlib import Path
from pdf2image import convert_from_path

import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile

from utils.parse_pdf import parse_doc
from utils.retrieval import retrieve, generate_response
from utils.embedding import create_nodes, build_corpus, load_corpus, list_collections

__dir__ = os.path.dirname(os.path.abspath(__file__))
pdf_dir = "pdf_docs"
persist_dir = Path(__dir__) / "chroma_storage"
parse_output_dir = Path(__dir__) / pdf_dir / "parse_results"


def build_knowledge_base(uploaded_files: List[UploadedFile]) -> List[Path]:
    if not os.path.exists(pdf_dir):
        os.makedirs(pdf_dir)
    for file in uploaded_files:
        try:
            file_path = os.path.join(pdf_dir, file.name)
            with open(file_path, "wb") as f:
                f.write(file.getbuffer())
        except Exception as e:
            st.error(f"Failed to load file {file.name}: {e}")

    doc_path_list = []
    if file.name.endswith(".pdf"):
        doc_path_list.append(Path(__dir__) / pdf_dir / file.name)
    # PDF parsing
    parse_doc(path_list=doc_path_list, output_dir=parse_output_dir)
    output_path_list = []  # Parsing result output directory
    for doc_path in doc_path_list:
        output_path = Path(parse_output_dir / doc_path.stem / "auto")
        output_path_list.append(output_path)
    # Document segmentation
    nodes_list = create_nodes(parsed_result_path_list=output_path_list)
    # Embedding
    build_corpus(nodes_list=nodes_list, persist_dir=persist_dir)

    return output_path_list


# Initialize session state
if 'history' not in st.session_state:
    st.session_state.history = []
if 'retriever' not in st.session_state:
    st.session_state.retriever = None
if 'output_path_list' not in st.session_state:
    st.session_state.output_path_list = None

st.set_page_config(
    page_title="RAG Chat and PDF Parsing",
    page_icon="📚",
    layout="wide"
)

st.title("📚 RAG Chat and PDF Parsing System")
st.markdown("---")

# Create two-column layout
col1, col2 = st.columns([1, 1])

# Left: RAG Chat
with col1:
    st.header("💬 RAG Chat")

    # Display chat history
    for msg in st.session_state.history:
        if msg["role"] == "user":
            st.chat_message("user").write(msg["content"])
        else:
            st.chat_message("assistant").write(msg["content"])

    # User input
    if question := st.chat_input("Please enter your question..."):
        st.session_state.history.append({"role": "user", "content": question})
        if st.session_state.retriever is not None:
            nodes = retrieve(
                query=question, retriever=st.session_state.retriever)
            response = generate_response(query=question, nodes=nodes)
            st.session_state.history.append(
                {"role": "assistant", "content": response})
            st.rerun()

    if st.button("Clear Chat"):
        st.session_state.history = []
        st.rerun()

    # Add collections dropdown
    st.markdown("---")
    st.subheader("📚 Load Knowledge Base")

    try:
        collections = list_collections(persist_dir=persist_dir)
        selected_collection = st.selectbox(
            "Select Knowledge Base",
            options=collections,
            help="Select the knowledge base to use"
        )

        if st.button("Load Knowledge Base"):
            if selected_collection:
                with st.spinner(f"Loading {selected_collection}..."):
                    # Call load_corpus function to load selected collection
                    try:
                        loaded_index = load_corpus(
                            corpus_name=selected_collection, persist_dir=persist_dir)
                        st.session_state.retriever = loaded_index.as_retriever(
                            similarity_top_k=5,
                            vector_store_query_mode="default",
                        )
                        st.success(
                            f"Successfully loaded knowledge base: {selected_collection}")
                    except Exception as e:
                        st.error(f"Failed to load knowledge base: {e}")

    except Exception as e:
        st.error(f"Failed to get knowledge base: {e}")
        st.selectbox(
            "Select Collection",
            options=["No available knowledge base"],
            disabled=True
        )

# Right: PDF upload and parsing
with col2:
    st.header("📄 PDF Upload and Parsing")

    uploaded_files = st.file_uploader(
        "Select PDF Files",
        type=['pdf'],
        help="Upload PDF files to view parsing results",
        accept_multiple_files=True
    )

    if uploaded_files:
        col_btn1, col_btn2 = st.columns([1, 1])

        with col_btn1:
            if st.button("Start Parsing", type="primary"):
                with st.spinner("Parsing PDF..."):
                    output_path_list = build_knowledge_base(
                        uploaded_files=uploaded_files)
                    # After successful parsing, save PDF file information for preview
                    st.session_state.output_path_list = output_path_list
                    st.success("PDF parsing completed!")

        with col_btn2:
            if st.button("Clear Results"):
                st.session_state.output_path_list = None
                st.rerun()

    # PDF preview area
    if st.session_state.output_path_list:
        st.markdown("---")
        st.subheader("📖 PDF Parsing Preview")
        for output_path in st.session_state.output_path_list:
            pdf_name = output_path.as_posix().split("/")[-2]
            with st.expander(f"📄 {pdf_name}", expanded=True):
                try:
                    # Convert PDF pages to images (only convert first few pages for performance)
                    images = convert_from_path(
                        output_path / (pdf_name + "_layout.pdf"), first_page=1, last_page=5)
                    num_pages = len(images)

                    if num_pages > 0:
                        # Create page number selector
                        page_num = st.selectbox(
                            f"Select page to preview ({pdf_name})",
                            range(1, num_pages + 1),
                            key=f"page_select_{pdf_name}"
                        )

                        # Display selected page image
                        if page_num:
                            st.image(
                                images[page_num - 1],
                                caption=f"Page {page_num}",
                                width="stretch"
                            )
                    else:
                        st.warning("Unable to convert PDF to images")

                except Exception as e:
                    st.error(f"PDF preview failed: {e}")

    else:
        st.info("👆 Please upload PDF files to view parsing results")

# Bottom information
st.markdown("---")
st.caption("🚀 RAG Chat and PDF Parsing Demo System based on Streamlit")
