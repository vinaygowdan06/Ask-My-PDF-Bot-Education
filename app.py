import streamlit as st
import time
from src.processor import PDFProcessor
from src.embedding import EmbeddingManager
from src.chat import ChatManager
from src.config import Config
import json
from langchain_core.documents import Document



st.set_page_config(page_title="Document Q&A Tool", page_icon="📄", layout="wide")

def inject_light_theme():
    """Apply a clean light theme and simple app styling."""
    st.markdown(
        """
        <style>
            :root {
                color-scheme: light;
            }
            body, .stApp, .main, .block-container, .css-18e3th9, .css-1n76uvr, div[data-testid="stAppViewContainer"] {
                background-color: #f7f7f7 !important;
                color: #1f2937 !important;
            }
            .stApp, .main, .block-container, .stMarkdown, .stText {
                color: #0f172a !important;
            }
            [data-testid="stSidebar"] {
                background-color: #ffffff !important;
                border-right: 1px solid #e5e7eb !important;
                min-width: 260px !important;
            }
            .css-1d391kg, .css-18e3th9 {
                padding: 1rem 1.2rem !important;
            }
            .stButton>button {
                border-radius: 10px !important;
                border: 1px solid #cbd5e1 !important;
                background-color: #4a90e2 !important;
                color: #ffffff !important;
                padding: 0.75rem 1rem !important;
                font-weight: 600 !important;
            }
            .stButton>button:hover {
                background-color: #3f7cc2 !important;
            }
            .secondary-button .stButton>button,
            .secondary-button button {
                border-radius: 10px !important;
                border: 1px solid #cbd5e1 !important;
                background-color: #ffffff !important;
                color: #1f2937 !important;
            }
            .secondary-button .stButton>button:hover,
            .secondary-button button:hover {
                background-color: #f1f5f9 !important;
            }
            .stButton>button,
            .stButton>button *,
            form .stButton>button,
            form .stButton>button *,
            form button[type="submit"],
            form button,
            form input[type="submit"],
            form button[type="submit"] *,
            form button *,
            form input[type="submit"] * {
                background-color: #ffffff !important;
                color: #0f172a !important;
                border: 1px solid #cbd5e1 !important;
                box-shadow: none !important;
            }
            .stButton>button:hover,
            form .stButton>button:hover,
            form button[type="submit"]:hover,
            form button:hover,
            form input[type="submit"]:hover {
                background-color: #ffffff !important;
            }
            form button, form button *, form input[type="submit"], form input[type="submit"] *,
            .stButton>button, .stButton>button *,
            button.stButton>button, button.stButton>button * {
                color: #0f172a !important;
                background-color: #ffffff !important;
            }
            .stAlert.success, .stAlert.success .stAlertMessage,
            [data-testid="stAlert"], [data-testid="stAlert"] * {
                color: #0f172a !important;
            }
            .stAlert.success {
                background-color: #dcfce7 !important;
                border-color: #bbf7d0 !important;
            }
            .stTextInput>div>div>input,
            .stTextArea>div>div>textarea,
            textarea, input {
                background-color: #ffffff !important;
                color: #1f2937 !important;
                border: 1px solid #d1d5db !important;
                border-radius: 12px !important;
                padding: 0.85rem !important;
            }
            .stTextInput>div>div>input:focus,
            .stTextArea>div>div>textarea:focus,
            textarea:focus, input:focus {
                border-color: #4a90e2 !important;
                box-shadow: 0 0 0 3px rgba(74, 144, 226, 0.12) !important;
            }
            .chat-card {
                background-color: #ffffff;
                border: 1px solid #e5e7eb;
                border-radius: 18px;
                padding: 1.2rem;
                box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
            }
            .message-card {
                border: 1px solid #e2e8f0;
                border-radius: 14px;
                padding: 1rem;
                margin-bottom: 1rem;
                background-color: #ffffff;
            }
            .message-card.user {
                background-color: #eff6ff;
                border-color: #dbeafe;
            }
            .file-row {
                border: 1px solid #e5e7eb;
                border-radius: 12px;
                padding: 0.85rem 0.95rem;
                margin-bottom: 0.75rem;
                background-color: #ffffff;
                display: flex;
                align-items: center;
                width: 100%;
                overflow: hidden;
            }
            .file-row span {
                display: block;
                width: 100%;
                overflow: hidden;
                text-overflow: ellipsis;
                white-space: nowrap;
                color: #0f172a;
            }
            .sidebar-card {
                border: 1px solid #e5e7eb;
                border-radius: 16px;
                background-color: #ffffff;
                padding: 1rem;
                margin-bottom: 1rem;
                box-shadow: 0 10px 25px rgba(15, 23, 42, 0.04);
            }
            .sidebar-header {
                font-size: 1.2rem;
                font-weight: 700;
                margin-bottom: 0.75rem;
            }
            .top-badge {
                display: inline-flex;
                align-items: center;
                gap: 0.5rem;
                padding: 0.65rem 1rem;
                border-radius: 999px;
                background-color: #e0f2fe;
                color: #0369a1;
                font-size: 0.95rem;
                font-weight: 700;
                margin-bottom: 1rem;
            }
            .sidebar-note {
                color: #475569;
                font-size: 0.95rem;
                line-height: 1.55;
                margin-bottom: 1rem;
            }
            div[data-testid="stFileUploader"], div[data-testid="stFileUploader"] * {
                background-color: transparent !important;
                color: #1f2937 !important;
                border: none !important;
            }
            div[data-testid="stFileUploader"] {
                padding: 0 !important;
                border: none !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def initialize_session_state():
    """
    Set up the app's session state with all necessary components.
    Prepares the document processor, embedding system, and chat handler.
    """
    if "processor" not in st.session_state:
        st.session_state.processor = PDFProcessor()
        
    if "embedding_manager" not in st.session_state:
        st.session_state.embedding_manager = EmbeddingManager()
        
    if "chat_manager" not in st.session_state:
        # Verify API key is configured
        if not Config.is_valid():
            st.error("API key is missing. Please set it in your .env file or deployment secrets.")
            return False
            
        st.session_state.chat_manager = ChatManager(Config.GOOGLE_API_KEY)
        
    if "messages" not in st.session_state:
        st.session_state.messages = []
        
    if "uploadedFiles" not in st.session_state:
        st.session_state.uploadedFiles = []
        
    return True

def process_documents(uploaded_files):
    """
    Handle the processing of uploaded PDF files.
    """
    try:
        with st.spinner("Analyzing files..."):
            all_documents = []
            
            for file in uploaded_files:
                # Extract content from each file using the processing pipeline
                documents = st.session_state.processor.process_document(file)
                all_documents.extend(documents)
                
            # Save the processed content in session state
            st.session_state.uploadedFiles = all_documents

            if not all_documents:
                st.warning("No readable content found. Ensure OCR tools are installed for scanned PDFs.")
                return False

            # Generate vector representations for the content
            success = st.session_state.embedding_manager.create_embeddings(all_documents)
            
            if success:
                # Link the search system to the chat handler
                st.session_state.chat_manager.set_retriever(
                    st.session_state.embedding_manager.retriever
                )
                st.success(f"Successfully analyzed {len(all_documents)} content sections!")
                return True
            else:
                st.error("Failed to generate vector data.")
                return False
                
    except Exception as e:
        st.error(f"Error during file analysis: {str(e)}")
        return False

def render_message(message):
    """Render a single chat message with a clean card layout."""
    role = message["role"]
    content = message["content"]
    label = "You" if role == "user" else "Assistant"
    css_class = "user" if role == "user" else "assistant"
    st.markdown(
        f"""
        <div class='message-card {css_class}'>
            <div style='font-size:0.93rem; font-weight:700; color:#0f172a; margin-bottom:0.5rem;'>{label}</div>
            <div style='font-size:0.97rem; color:#334155; white-space:pre-wrap;'>{content}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_source_details(sources):
    """Show unique source details under the assistant response."""
    unique = {}
    for src in sources:
        if not isinstance(src, dict):
            continue
        md = src.get("metadata", {}) or {}
        key = (md.get("source"), md.get("page"), md.get("segment_id"))
        snippet = src.get("text")
        if key in unique:
            if snippet and snippet not in unique[key]["snippets"]:
                unique[key]["snippets"].append(snippet)
        else:
            unique[key] = {"metadata": md, "snippets": [snippet] if snippet else []}

    for i, ((source_name, page, chunk_id), entry) in enumerate(unique.items()):
        md = entry["metadata"]
        snippets = entry["snippets"]
        page_image_b64 = md.get("page_image")
        bboxes = md.get("bboxes", []) or []
        img_w = md.get("page_image_width")
        img_h = md.get("page_image_height")

        header = f"Source {i+1}: {source_name or 'unknown'} (page {page or '?'})"
        with st.expander(header, expanded=False):
            if snippets:
                for s in snippets:
                    st.markdown(f"- {s}")

            if page_image_b64 and img_w and img_h:
                boxes_html = ""
                for bbox in bboxes:
                    try:
                        x0, y0, x1, y1 = bbox
                        left = (x0 / img_w) * 100 if img_w else 0
                        top = (y0 / img_h) * 100 if img_h else 0
                        width = ((x1 - x0) / img_w) * 100 if img_w else 0
                        height = ((y1 - y0) / img_h) * 100 if img_h else 0
                        boxes_html += f"<div style='position:absolute;left:{left}%;top:{top}%;width:{width}%;height:{height}%;border:3px solid rgba(255,0,0,0.8);box-sizing:border-box;'></div>"
                    except Exception:
                        continue

                html = f"""
                <div style='position:relative;display:inline-block;border:1px solid #e2e8f0;'>
                  <img src='data:image/png;base64,{page_image_b64}' style='max-width:600px;height:auto;display:block' />
                  <div style='position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none;'>
                    {boxes_html}
                  </div>
                </div>
                """
                st.components.v1.html(html, height=450)
            else:
                st.markdown(f"**Metadata:** {md}")


def main():
    """Main application entry point."""
    inject_light_theme()
    if not initialize_session_state():
        return

    st.markdown(
        """
        <div style='max-width:980px; padding:1rem 0 1.5rem 0;'>
            <div class='top-badge'>Ask any document question</div>
            <div style='font-size:2.4rem; font-weight:800; color:#111827; margin-bottom:0.35rem;'>Document Q&A Assistant</div>
            <div style='color:#475569; font-size:1rem; line-height:1.75;'>Upload documents, extract content, and ask questions using a bright, clean workspace.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("<div class='sidebar-card'>", unsafe_allow_html=True)
        st.markdown("<div class='sidebar-header'>Document Input</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='sidebar-note'>Upload your PDF files here. Once processed, the chat assistant can answer questions based on the document content.</div>",
            unsafe_allow_html=True,
        )

        selected_files = st.file_uploader(
            "Upload your PDF files",
            type=['pdf'],
            accept_multiple_files=True,
            key='file_upload_ui'
        )

        if selected_files:
            analyze_button = st.button("Analyze Files")
            if analyze_button:
                process_documents(selected_files)

        if st.session_state.uploadedFiles:
            uploaded_sources = sorted({
                doc.metadata.get("source")
                for doc in st.session_state.uploadedFiles
                if getattr(doc, "metadata", None) and doc.metadata.get("source")
            })
            st.markdown("</div>", unsafe_allow_html=True)
            st.markdown("<div class='sidebar-card'>", unsafe_allow_html=True)
            st.markdown("<div class='sidebar-header'>Uploaded Files</div>", unsafe_allow_html=True)
            for source_name in uploaded_sources:
                st.markdown(
                    f"<div class='file-row'><span>{source_name}</span></div>",
                    unsafe_allow_html=True,
                )
            st.markdown("<div style='margin-top:0.75rem; font-size:0.95rem; color:#475569;'>Processed content is ready for chat.</div>", unsafe_allow_html=True)
            if st.button("Reset Chat", key="reset_chat"):
                st.session_state.messages = []
                st.session_state.chat_manager.reset_conversation()
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)
            st.markdown("<div class='sidebar-card secondary-button'>", unsafe_allow_html=True)
            if st.button("Clear Content", key="clear_content"):
                st.session_state.uploadedFiles = []
                if hasattr(st.session_state.embedding_manager, 'clear_embeddings'):
                    st.session_state.embedding_manager.clear_embeddings()
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.markdown("</div>", unsafe_allow_html=True)

    left_spacer, center_col, right_spacer = st.columns([1, 5, 1])
    with center_col:
        st.markdown("<div class='chat-card'>", unsafe_allow_html=True)

        if not st.session_state.messages:
            st.markdown(
                "<div style='padding:1.2rem 0; color:#475569; font-size:1rem;'>Start by uploading files and asking a question. The assistant will use the document content to answer.</div>",
                unsafe_allow_html=True,
            )

        assistant_sources = []
        with st.form(key="query_form", clear_on_submit=True):
            input_col, button_col = st.columns([8, 1.3])
            question_text = input_col.text_input(
                "",
                placeholder="Ask something about your document...",
                label_visibility="collapsed",
            )
            ask_pressed = button_col.form_submit_button("Ask")

            if ask_pressed and question_text:
                st.session_state.messages.append({"role": "user", "content": question_text})
                if not st.session_state.uploadedFiles:
                    st.session_state.messages.append({"role": "assistant", "content": "Please add and analyze PDF files first!"})
                else:
                    with st.spinner("Generating answer..."):
                        if hasattr(st.session_state.embedding_manager, 'retriever') and st.session_state.embedding_manager.retriever:
                            assistant_response = st.session_state.chat_manager.generate_response(question_text, [])
                        else:
                            relevant_docs = st.session_state.embedding_manager.search(question_text)
                            assistant_response = st.session_state.chat_manager.generate_response(question_text, relevant_docs)

                        answer = ""
                        if isinstance(assistant_response, str):
                            try:
                                parsed = json.loads(assistant_response)
                                if isinstance(parsed, dict) and ("answer" in parsed or "sources" in parsed):
                                    assistant_response = parsed
                            except Exception:
                                pass

                        sources = []
                        if isinstance(assistant_response, dict):
                            answer = assistant_response.get("answer", "")
                            sources = assistant_response.get("sources", []) or []
                        else:
                            answer = str(assistant_response)

                        st.session_state.messages.append({"role": "assistant", "content": answer})
                        assistant_sources = sources

        if st.session_state.messages:
            for message in st.session_state.messages:
                render_message(message)

        if assistant_sources:
            render_source_details(assistant_sources)

        if st.session_state.messages:
            st.markdown("<div style='margin-top:1rem; color:#64748b; font-size:0.9rem;'>Chat history is preserved while the page session is active.</div>", unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()