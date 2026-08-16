# NotebookLM Clone — RAG local (M1)

Application Streamlit de type NotebookLM : documents locaux, recherche sémantique et RAG via Ollama (aucun appel API externe).

## Fichiers principaux

| Fichier | Rôle |
|---------|------|
| `app.py` | **Application principale** (entrée du projet, conforme au sujet) |
| `ingestion.py` | Module d’aide : pipeline d’indexation (Étape 2) |
| `requirements.txt` | Dépendances Python |

Le sujet demande le code de l’application dans `app.py`.  
`ingestion.py` ne remplace pas `app.py` : il factorise uniquement l’ingestion pour garder `app.py` lisible.

## Lancer l’application

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Ollama doit tourner en local (`ollama run mistral` ou équivalent).
