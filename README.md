# NotebookLM Clone — RAG local (M1)

Application Streamlit type NotebookLM : documents locaux, recherche sémantique et RAG via Ollama (aucun appel API externe).

## Fichiers

| Fichier | Rôle |
|---------|------|
| `app.py` | Application principale (entrée du projet) |
| `ingestion.py` | Étape 2 : extraction → chunks → embeddings → Chroma |
| `rag.py` | Étapes 3–4 : retrieval + PromptTemplate + Ollama |
| `requirements.txt` | Dépendances Python |

## Modes (toggle)

- **OFF** : recherche sémantique (extraits bruts + source, sans LLM)
- **ON** : assistant RAG (contexte → prompt strict → Ollama + sources dépliables)

## Lancer

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama run mistral
streamlit run app.py
```

## Notes

- Chunking : taille 1000, overlap 200 (justifié dans `ingestion.py`)
- Embeddings : `HuggingFaceEmbeddings` + `all-MiniLM-L6-v2` (local)
- L'index Chroma est persisté dans `data/chroma/` et rechargé au démarrage
