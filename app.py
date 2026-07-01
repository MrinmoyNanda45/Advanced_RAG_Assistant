import asyncio
import time
import streamlit as st

from rag_utils import (
    process_files,
    ask_question,
    load_conversation_history
)

try:
    asyncio.get_event_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

st.set_page_config(
    page_title="Advanced RAG Assistant",
    page_icon="📄",
    layout="wide"
)

# -----------------------
# Session State
# -----------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# -----------------------
# Header
# -----------------------

st.title("📄 Advanced RAG Assistant")
st.caption(
    "Chat with PDFs, CSVs and Text files using Gemini + ChromaDB"
)

# -----------------------
# Sidebar
# -----------------------

with st.sidebar:

    st.header("⚙️ Configuration")

    uploaded_files = st.file_uploader(
        "Upload Documents",
        type=["pdf", "csv", "txt"],
        accept_multiple_files=True
    )

    chunk_size = st.slider(
        "Chunk Size",
        300,
        2000,
        1000
    )

    chunk_overlap = st.slider(
        "Chunk Overlap",
        0,
        500,
        200
    )

    top_k = st.slider(
        "Top-K Retrieval",
        1,
        10,
        5
    )

    st.info(
        f"""
Chunk Size: {chunk_size}

Chunk Overlap: {chunk_overlap}

Top-K: {top_k}
"""
    )

    if st.button("🗑 Clear Chat"):

        st.session_state.messages = []
        st.rerun()

    if st.button("🚀 Process Documents"):

        if uploaded_files:

            start = time.time()

            with st.spinner("Processing Documents..."):

                total_chunks = process_files(
                    uploaded_files,
                    chunk_size,
                    chunk_overlap
                )

            processing_time = round(
                time.time() - start,
                2
            )

            st.success(
                f"""
Processed Successfully

Chunks Created: {total_chunks}

Time Taken: {processing_time}s
"""
            )

    st.divider()

    st.subheader("📂 Uploaded Files")

    if uploaded_files:

        for file in uploaded_files:

            st.write(
                f"📄 {file.name}"
            )

            st.caption(
                f"{round(file.size/1024,2)} KB"
            )

# -----------------------
# Chat History Display
# -----------------------

for msg in st.session_state.messages:

    with st.chat_message(
        msg["role"]
    ):
        st.markdown(msg["content"])

# -----------------------
# Chat Input
# -----------------------

query = st.chat_input(
    "Ask anything about your documents..."
)

if query:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": query
        }
    )

    with st.chat_message("user"):
        st.markdown(query)

    start_time = time.time()

    with st.spinner("Searching..."):

        answer, sources, chunk_count = ask_question(
            query,
            top_k
        )

    response_time = round(
        time.time() - start_time,
        2
    )

    with st.chat_message("assistant"):

        placeholder = st.empty()

        streamed = ""

        for word in answer.split():

            streamed += word + " "

            placeholder.markdown(streamed)

            time.sleep(0.02)

        st.divider()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Retrieved Chunks",
            chunk_count
        )

        col2.metric(
            "Top-K",
            top_k
        )

        col3.metric(
            "Response Time",
            f"{response_time}s"
        )

        with st.expander(
            "📚 Sources"
        ):

            for src in sources:

                st.write(
                    f"📄 {src['file']}"
                )

                st.write(
                    f"Page: {src['page']}"
                )

                st.divider()

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

# -----------------------
# Footer Analytics
# -----------------------

st.divider()

with st.expander(
    "📊 Retrieval Parameters"
):

    st.json(
        {
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "top_k": top_k
        }
    )

with st.expander(
    "📝 Conversation History"
):

    history = load_conversation_history()

    st.json(history)