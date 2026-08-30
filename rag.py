"""Pipeline RAG : retrieval (Étape 3) + prompt strict + Ollama (Étape 4)."""

from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate

# Nombre d'extraits envoyés au LLM / affichés
TOP_K = 4

# Modèles cités dans le sujet (doivent être déjà tirés via ollama)
DEFAULT_MODEL = "mistral"
AVAILABLE_MODELS = ["mistral", "qwen2.5-coder", "phi3", "phi3:3.8b"]

# Prompt strict : réponse uniquement à partir du contexte fourni
RAG_TEMPLATE = """Tu es un assistant documentaire local.
Réponds UNIQUEMENT à partir du contexte ci-dessous.
Si l'information n'y figure pas, dis clairement que tu ne peux pas répondre avec les documents fournis.
N'invente rien. Réponds en français, de façon claire et concise.

Contexte :
{context}

Question :
{question}

Réponse :"""

RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=RAG_TEMPLATE,
)


def retrieve_chunks(question: str, vectorstore, k: int = TOP_K) -> list[dict]:
    """Récupère les chunks les plus proches dans Chroma (sans LLM)."""
    docs = vectorstore.similarity_search(question, k=k)
    return [
        {
            "source": doc.metadata.get("source", "inconnu"),
            "content": doc.page_content,
        }
        for doc in docs
    ]


def build_context(chunks: list[dict]) -> str:
    """Assemble les extraits en un seul bloc de contexte."""
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        parts.append(
            f"[Extrait {i} | source: {chunk['source']}]\n{chunk['content']}"
        )
    return "\n\n".join(parts)


def answer_with_rag(question: str, chunks: list[dict], model: str = DEFAULT_MODEL) -> str:
    """Génère une réponse contrainte par le contexte (Ollama local)."""
    if not chunks:
        return "Aucun extrait pertinent trouvé dans l'index."

    context = build_context(chunks)
    llm = Ollama(model=model, temperature=0)

    # Chaîne LangChain : PromptTemplate → LLM local
    chain = RAG_PROMPT | llm
    return chain.invoke({"context": context, "question": question})
