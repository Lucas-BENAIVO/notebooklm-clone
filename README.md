# NotebookLM Clone — RAG local (M1)

Application Streamlit de type NotebookLM : documents locaux, recherche sémantique et RAG via Ollama (aucun appel API externe).

## Fichiers principaux

| Fichier | Rôle |
|---------|------|
| `app.py` | **Application principale** (entrée du projet, conforme au sujet) |
| `ingestion.py` | Indexation : extraction → chunks → embeddings → Chroma |
| `rag.py` | Recherche sémantique + génération RAG (PromptTemplate + Ollama) |
| `requirements.txt` | Dépendances Python |

Le sujet demande le code de l’application dans `app.py`.  
`ingestion.py` et `rag.py` sont des modules d’aide pour garder `app.py` lisible.

## Modes (toggle)

- **OFF** : recherche sémantique pure (extraits + source, sans LLM)
- **ON** : assistant RAG (contexte → prompt strict → Ollama + sources dépliables)

## Lancer l’application

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama run mistral
streamlit run app.py
```
