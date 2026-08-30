# Étapes 3-4 : RAG

from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate

# Top k
TOP_K = 4

# Modèle défaut
DEFAULT_MODEL = "mistral"
AVAILABLE_MODELS = ["mistral", "qwen2.5-coder", "phi3", "phi3:3.8b"]

# Prompt strict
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
    # Recherche sémantique
    docs = vectorstore.similarity_search(question, k=k)
    return [
        {
            "source": doc.metadata.get("source", "inconnu"),
            "content": doc.page_content,
        }
        for doc in docs
    ]


def build_context(chunks: list[dict]) -> str:
    # Assemble contexte
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        parts.append(
            f"[Extrait {i} | source: {chunk['source']}]\n{chunk['content']}"
        )
    return "\n\n".join(parts)


def answer_with_rag(question: str, chunks: list[dict], model: str = DEFAULT_MODEL) -> str:
    # Réponse Ollama
    if not chunks:
        return "Aucun extrait pertinent trouvé dans l'index."

    context = build_context(chunks)
    llm = Ollama(model=model, temperature=0)

    # Prompt → LLM
    chain = RAG_PROMPT | llm
    return chain.invoke({"context": context, "question": question})
