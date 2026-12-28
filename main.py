import sys
import threading
import tempfile
import shutil
from pathlib import Path
from typing import List, Dict, Any

root_dir = Path(__file__).resolve().parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import gradio as gr
from app.config import settings
from app.ingestion import ingest_documents
from app.retrieval import ChromaVectorStore, VectorRetriever
from app.generation import RAGGenerator, CitationFormatter

_runtime_lock = threading.Lock()
_runtime = None


def get_runtime():
    """Initialize database and retrieval only inside an application callback."""
    global _runtime
    if _runtime is None:
        with _runtime_lock:
            if _runtime is None:
                store = ChromaVectorStore()
                _runtime = (
                    store,
                    VectorRetriever(vector_store=store),
                    RAGGenerator(),
                )
    return _runtime


def process_ingestion(files: List[Any]) -> tuple[str, str]:
    vector_store, _, _ = get_runtime()
    if not files:
        return "⚠️ Please select at least one PDF or TXT file to ingest.", get_db_stats()

    with tempfile.TemporaryDirectory(prefix="rag-upload-") as temp_dir:
        data_dir = Path(temp_dir)
        for index, file_obj in enumerate(files):
            file_path_str = getattr(file_obj, "name", str(file_obj))
            # Keep each uploaded file in its own directory so duplicate names
            # cannot overwrite one another; ingestion walks subdirectories.
            file_dir = data_dir / f"file-{index:04d}"
            file_dir.mkdir()
            dest_path = file_dir / Path(file_path_str).name
            shutil.copyfile(file_path_str, dest_path)

        result = ingest_documents(path=data_dir, vector_store=vector_store, reset=False)
    status_msg = f"**Status**: {result.get('status', '').upper()}\n\n{result.get('message', '')}\n\n"
    status_msg += f"- **Files Processed**: {result.get('files_processed', 0)}\n"
    status_msg += f"- **Pages Processed**: {result.get('pages_processed', 0)}\n"
    status_msg += f"- **Chunks Stored**: {result.get('chunks_stored', 0)}\n"
    status_msg += f"- **Total DB Chunks**: {result.get('total_chunks_in_db', 0)}"

    return status_msg, get_db_stats()


def handle_query(query: str, top_k: int, history: List[Dict[str, str]]) -> tuple[List[Dict[str, str]], str]:
    if not query or not query.strip():
        return history, ""

    vector_store, retriever, generator = get_runtime()
    if vector_store.get_count() == 0:
        warning_msg = "⚠️ The document vector database is empty. Please upload and ingest a document first."
        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": warning_msg})
        return history, ""

    retrieved_chunks = retriever.retrieve(query=query, top_k=int(top_k))
    result = generator.generate(query=query, retrieved_chunks=retrieved_chunks)

    clean_answer = result.answer
    if "\n\nSources:\n" in clean_answer:
        clean_answer = clean_answer.split("\n\nSources:\n")[0]
    elif "\nSources:\n" in clean_answer:
        clean_answer = clean_answer.split("\nSources:\n")[0]

    citations_html = CitationFormatter.format_citations_badges(result.citations) if result.citations else ""

    formatted_response = clean_answer
    if citations_html:
        formatted_response += f"\n\n---\n**📌 Verified Sources & References**:\n{citations_html}"

    history.append({"role": "user", "content": query})
    history.append({"role": "assistant", "content": formatted_response})
    return history, ""


def get_db_stats() -> str:
    vector_store, _, _ = get_runtime()
    count = vector_store.get_count()
    return f"**Indexed Chunks in Vector DB**: `{count}`"


custom_css = """
.citation-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background-color: rgba(56, 189, 248, 0.15);
    color: #38bdf8;
    border: 1px solid rgba(56, 189, 248, 0.35);
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 0.85rem;
    margin: 4px 4px 4px 0;
    font-weight: 500;
}
"""

with gr.Blocks(title="Ask My Docs — RAG Document Assistant", css=custom_css, theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 📚 Ask My Docs — RAG Document Assistant
        Upload domain documents (PDF / TXT) to perform semantic vector retrieval and generate grounded answers with source citations.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📄 Document Ingestion Hub")
            file_input = gr.File(
                label="Upload PDF or TXT files",
                file_count="multiple",
                file_types=[".pdf", ".txt", ".md"]
            )
            ingest_btn = gr.Button("🚀 Ingest Documents", variant="primary")
            ingest_status = gr.Markdown()
            db_stats = gr.Markdown(value="Sign in to view indexed document statistics.")

        with gr.Column(scale=2):
            gr.Markdown("### 💬 Interactive Q&A Session")
            chatbot = gr.Chatbot(label="Chat History", height=450)
            query_input = gr.Textbox(
                label="Ask a detailed question about your documents...",
                placeholder="What is this document about?",
                lines=2
            )
            with gr.Row():
                top_k_slider = gr.Slider(
                    minimum=1,
                    maximum=10,
                    value=settings.TOP_K,
                    step=1,
                    label="Top-K Context Chunks"
                )
                submit_btn = gr.Button("Submit Question", variant="primary")

    ingest_btn.click(
        fn=process_ingestion,
        inputs=[file_input],
        outputs=[ingest_status, db_stats]
    )

    submit_btn.click(
        fn=handle_query,
        inputs=[query_input, top_k_slider, chatbot],
        outputs=[chatbot, query_input]
    )

    query_input.submit(
        fn=handle_query,
        inputs=[query_input, top_k_slider, chatbot],
        outputs=[chatbot, query_input]
    )

if __name__ == "__main__":
    username = settings.APP_USERNAME.strip()
    password = settings.APP_PASSWORD
    placeholder_password = password.strip().lower() in {
        "replace-with-a-strong-password", "your-password", "placeholder"
    }
    auth = (username, password) if username and password and not placeholder_password else None
    demo.queue().launch(
        server_name="0.0.0.0" if auth else "127.0.0.1",
        server_port=7860,
        auth=auth,
    )
