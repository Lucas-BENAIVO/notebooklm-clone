from pathlib import Path

import streamlit as st

from ingestion import get_embeddings, ingest_uploaded_files

# App principale : streamlit run app.py
# ingestion.py : pipeline d'indexation (Étape 2)

APP_DIR = Path(__file__).resolve().parent
FAVICON = APP_DIR / "assets" / "favicon.svg"
DATA_DIR = APP_DIR / "data"

st.set_page_config(
    page_title="NotebookLM Clone (RAG Local)",
    page_icon=str(FAVICON),
    layout="wide",
)

# Styles UI
st.markdown(
    """
    <style>
      .status-line {
        font-size: 0.875rem;
        line-height: 1.4;
        color: #334155;
        padding: 0.45rem 0 0.45rem 0.75rem;
        margin: 0.35rem 0;
        border-left: 2px solid #94a3b8;
      }
      .status-line strong {
        font-weight: 600;
        color: #0f172a;
      }
      .status-muted {
        border-left-color: #cbd5e1;
        color: #64748b;
      }
      .status-ok {
        border-left-color: #334155;
      }
      .status-alert {
        border-left-color: #64748b;
        color: #475569;
      }
      h1, h2 { letter-spacing: -0.02em; }
    </style>
    """,
    unsafe_allow_html=True,
)


def status_line(label: str, value: str, kind: str = "muted") -> None:
    """Affiche un statut dans la sidebar."""
    st.markdown(
        f'<div class="status-line status-{kind}">'
        f"<strong>{label}</strong> · {value}"
        f"</div>",
        unsafe_allow_html=True,
    )


# État de session
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "index_feedback" not in st.session_state:
    st.session_state.index_feedback = None
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0
if "embeddings" not in st.session_state:
    st.session_state.embeddings = None

# Sidebar
with st.sidebar:
    st.header("Documents")
    st.caption("PDF, Markdown ou TXT — traitement local uniquement.")

    uploaded_files = st.file_uploader(
        "Fichiers",
        type=["pdf", "md", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    index_clicked = st.button(
        "Indexer les documents",
        type="primary",
        use_container_width=True,
    )

    st.divider()

    st.subheader("Mode")
    use_llm = st.toggle(
        "Assistant RAG (LLM)",
        value=False,
        help="OFF : recherche sémantique. ON : réponse via Ollama.",
    )

    if use_llm:
        status_line("Mode", "Assistant RAG · Ollama", "ok")
    else:
        status_line("Mode", "Recherche sémantique", "muted")

    if st.session_state.vectorstore is None:
        status_line("Index", "Aucun document indexé", "muted")
    else:
        status_line(
            "Index",
            f"Prêt · {st.session_state.chunk_count} chunks",
            "ok",
        )

    if st.session_state.index_feedback:
        kind, text = st.session_state.index_feedback
        status_line("Action", text, kind)

# Indexation (Étape 2)
if index_clicked:
    if not uploaded_files:
        st.session_state.index_feedback = ("alert", "Ajoutez au moins un fichier")
        st.rerun()
    else:
        try:
            with st.spinner("Indexation en cours…"):
                # Embeddings chargés une fois par session
                if st.session_state.embeddings is None:
                    st.session_state.embeddings = get_embeddings()

                vectorstore, n_files, n_chunks = ingest_uploaded_files(
                    uploaded_files,
                    DATA_DIR,
                    st.session_state.embeddings,
                )

            st.session_state.vectorstore = vectorstore
            st.session_state.chunk_count = n_chunks
            st.session_state.index_feedback = (
                "ok",
                f"{n_files} fichier(s) · {n_chunks} chunks indexés",
            )
        except Exception as exc:
            st.session_state.index_feedback = ("alert", f"Échec de l'indexation : {exc}")

        st.rerun()

# Chat
st.title("NotebookLM Clone")
st.caption("Interrogez vos documents.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Votre question…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Étapes 3 et 4 à brancher
    if use_llm:
        reply = (
            f"*(Mode RAG — à implémenter)*\n\n"
            f"Question reçue : « {prompt} »\n\n"
            "Prochaine étape : retrieval + prompt + Ollama."
        )
    else:
        reply = (
            f"*(Mode recherche sémantique — à implémenter)*\n\n"
            f"Question reçue : « {prompt} »\n\n"
            "Prochaine étape : similarité dans Chroma + affichage des chunks."
        )

    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)
