# Étape 2 : ingestion

from pathlib import Path
import shutil

from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Taille chunks
CHUNK_SIZE = 1000
# Chevauchement chunks
CHUNK_OVERLAP = 200

# Modèle embeddings
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def save_uploads(uploaded_files, upload_dir: Path) -> list[Path]:
    # Sauve uploads
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []

    for uploaded in uploaded_files:
        path = upload_dir / uploaded.name
        path.write_bytes(uploaded.getbuffer())
        saved_paths.append(path)

    return saved_paths


def load_documents(file_paths: list[Path]) -> list:
    # Extrait texte
    documents = []

    for path in file_paths:
        suffix = path.suffix.lower()

        if suffix == ".pdf":
            loader = PyMuPDFLoader(str(path))
        elif suffix in {".txt", ".md"}:
            loader = TextLoader(str(path), encoding="utf-8")
        else:
            continue

        docs = loader.load()

        # Métadonnée source
        for doc in docs:
            doc.metadata["source"] = path.name

        documents.extend(docs)

    return documents


def split_documents(documents: list) -> list:
    # Découpe chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(documents)


def get_embeddings() -> HuggingFaceEmbeddings:
    # Charge embeddings
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def count_chunks(vectorstore) -> int:
    # Compte chunks
    try:
        return vectorstore._collection.count()
    except Exception:
        return 0


def load_vectorstore(persist_dir: Path, embeddings: HuggingFaceEmbeddings):
    # Charge Chroma
    if not persist_dir.exists() or not any(persist_dir.iterdir()):
        return None

    return Chroma(
        persist_directory=str(persist_dir),
        embedding_function=embeddings,
    )


def build_vectorstore(chunks: list, persist_dir: Path, embeddings: HuggingFaceEmbeddings):
    # Construit Chroma
    if persist_dir.exists():
        shutil.rmtree(persist_dir)

    persist_dir.mkdir(parents=True, exist_ok=True)

    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(persist_dir),
    )


def ingest_uploaded_files(uploaded_files, data_dir: Path, embeddings: HuggingFaceEmbeddings):
    # Pipeline complet
    upload_dir = data_dir / "uploads"
    persist_dir = data_dir / "chroma"

    saved_paths = save_uploads(uploaded_files, upload_dir)
    documents = load_documents(saved_paths)

    if not documents:
        raise ValueError("Aucun texte extractible dans les fichiers fournis.")

    chunks = split_documents(documents)
    vectorstore = build_vectorstore(chunks, persist_dir, embeddings)

    return vectorstore, len(saved_paths), len(chunks)
