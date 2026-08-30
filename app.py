import logging
from pathlib import Path

import streamlit as st

from ingestion import (
    count_chunks,
    get_embeddings,
    ingest_uploaded_files,
    load_vectorstore,
)
from rag import AVAILABLE_MODELS, DEFAULT_MODEL, answer_with_rag, retrieve_chunks

# App principale : streamlit run app.py
# ingestion.py : Étape 2 | rag.py : Étapes 3 et 4

# Réduit le bruit des libs ML dans le terminal
logging.getLogger("transformers").setLevel(logging.ERROR)

APP_DIR = Path(__file__).resolve().parent
FAVICON = APP_DIR / "assets" / "favicon.svg"
DATA_DIR = APP_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma"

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


@st.cache_resource(show_spinner="Chargement du modèle d'embeddings…")
def cached_embeddings():
    """Cache le modèle d'embeddings (évite de le recharger à chaque rerun)."""
    return get_embeddings()


def status_line(label: str, value: str, kind: str = "muted") -> None:
    """Affiche un statut dans la sidebar."""
    st.markdown(
        f'<div class="status-line status-{kind}">'
        f"<strong>{label}</strong> · {value}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_message(message: dict) -> None:
    """Affiche un message + sources (brut ou dépliable selon le mode)."""
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        sources = message.get("sources", [])
        if not sources:
            return

        mode = message.get("mode", "semantic")

        # Étape 3 : extraits bruts visibles (audit de l'index)
        if mode == "semantic":
            for i, src in enumerate(sources, start=1):
                st.markdown(f"**Extrait {i} · `{src['source']}`**")
                st.text(src["content"])
            return

        # Étape 4 : transparence sous la réponse LLM
        for i, src in enumerate(sources, start=1):
            with st.expander(f"Contexte {i} · {src['source']}"):
                st.text(src["content"])


def init_session() -> None:
    """Initialise la session et recharge Chroma si déjà indexé."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "index_feedback" not in st.session_state:
        st.session_state.index_feedback = None
    if "embeddings" not in st.session_state:
        st.session_state.embeddings = cached_embeddings()
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = load_vectorstore(
            CHROMA_DIR,
            st.session_state.embeddings,
        )
    if "chunk_count" not in st.session_state:
        vs = st.session_state.vectorstore
        st.session_state.chunk_count = count_chunks(vs) if vs is not None else 0


init_session()

# Sidebar
with st.sidebar:
    st.header("Documents")
    st.caption("PDF, Markdown ou TXT — 100 % local.")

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
        default_idx = (
            AVAILABLE_MODELS.index(DEFAULT_MODEL)
            if DEFAULT_MODEL in AVAILABLE_MODELS
            else 0
        )
        ollama_model = st.selectbox(
            "Modèle Ollama",
            options=AVAILABLE_MODELS,
            index=default_idx,
            help="Exemples du sujet : mistral, qwen2.5-coder.",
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

    st.divider()
    if st.button("Effacer l'historique", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Indexation (Étape 2)
if index_clicked:
    if not uploaded_files:
        st.session_state.index_feedback = ("alert", "Ajoutez au moins un fichier")
        st.rerun()
    else:
        try:
            with st.spinner("Indexation en cours…"):
                # Libère l'ancienne base avant reconstruction
                st.session_state.vectorstore = None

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
st.caption("Interrogez vos documents — aucun appel API externe.")

for message in st.session_state.messages:
    render_message(message)

if prompt := st.chat_input("Votre question…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    sources = []
    mode = "semantic"
    reply = ""

    if st.session_state.vectorstore is None:
        reply = "Aucun document indexé. Uploadez des fichiers puis cliquez sur Indexer."
    elif use_llm:
        # Étape 4 : RAG complet
        mode = "rag"
        sources = retrieve_chunks(prompt, st.session_state.vectorstore)
        try:
            with st.spinner("Génération via Ollama…"):
                reply = answer_with_rag(prompt, sources, model=ollama_model)
        except Exception as exc:
            reply = (
                "Impossible de joindre Ollama. "
                "Vérifiez `ollama serve` et que le modèle est disponible.\n\n"
                f"Détail : {exc}"
            )
    else:
        # Étape 3 : recherche sémantique pure (pas de LLM)
        mode = "semantic"
        sources = retrieve_chunks(prompt, st.session_state.vectorstore)
        if not sources:
            reply = "Aucun extrait pertinent trouvé dans l'index."
        else:
            reply = (
                f"**Recherche sémantique** — {len(sources)} extrait(s) "
                "le(s) plus proche(s) (contenu brut + fichier source) :"
            )

    assistant_message = {
        "role": "assistant",
        "content": reply,
        "sources": sources,
        "mode": mode,
    }
    st.session_state.messages.append(assistant_message)
    render_message(assistant_message)
