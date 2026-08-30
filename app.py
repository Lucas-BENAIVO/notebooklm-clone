from pathlib import Path

import streamlit as st

from ingestion import get_embeddings, ingest_uploaded_files
from rag import DEFAULT_MODEL, answer_with_rag, retrieve_chunks

# App principale : streamlit run app.py
# ingestion.py : indexation (Étape 2)
# rag.py : recherche + génération RAG (Étapes 3 et 4)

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


def render_message(message: dict) -> None:
    """Affiche un message (réponse + extraits dépliables)."""
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        sources = message.get("sources", [])
        if not sources:
            return

        # Transparence : vérifier le contexte utilisé (Étapes 3 et 4)
        label = message.get("sources_label", "Extraits")
        for i, src in enumerate(sources, start=1):
            with st.expander(f"{label} {i} · {src['source']}"):
                st.markdown(src["content"])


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

    ollama_model = DEFAULT_MODEL
    if use_llm:
        ollama_model = st.selectbox(
            "Modèle Ollama",
            options=["mistral", "phi3", "phi3:3.8b"],
            index=0,
            help="Doit être déjà téléchargé via ollama pull / run.",
        )
        status_line("Mode", f"Assistant RAG · {ollama_model}", "ok")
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
    render_message(message)

if prompt := st.chat_input("Votre question…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    sources = []
    sources_label = "Extrait"
    reply = ""

    if st.session_state.vectorstore is None:
        reply = "Aucun document indexé. Uploadez des fichiers puis cliquez sur Indexer."
    elif use_llm:
        # Étape 4 : RAG complet (retrieval + prompt + Ollama)
        sources = retrieve_chunks(prompt, st.session_state.vectorstore)
        sources_label = "Contexte"
        try:
            with st.spinner("Génération via Ollama…"):
                reply = answer_with_rag(prompt, sources, model=ollama_model)
        except Exception as exc:
            reply = (
                "Impossible de joindre Ollama. "
                "Vérifiez que le service tourne (`ollama serve`) "
                f"et que le modèle « {ollama_model} » est disponible.\n\n"
                f"Détail : {exc}"
            )
    else:
        # Étape 3 : recherche sémantique pure (pas de LLM)
        sources = retrieve_chunks(prompt, st.session_state.vectorstore)
        sources_label = "Extrait"
        if not sources:
            reply = "Aucun extrait pertinent trouvé dans l'index."
        else:
            reply = (
                f"**Recherche sémantique** — {len(sources)} extrait(s) "
                "le(s) plus proche(s).\n\n"
                "Ouvrez chaque extrait ci-dessous (contenu brut + fichier source)."
            )

    assistant_message = {
        "role": "assistant",
        "content": reply,
        "sources": sources,
        "sources_label": sources_label,
    }
    st.session_state.messages.append(assistant_message)
    render_message(assistant_message)
