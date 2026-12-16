<div align="center">

# § RAG Réglementaire Bancaire

**Assistant de recherche sémantique sur la supervision bancaire européenne (BCE / EBA)**

![Python](https://img.shields.io/badge/Python-3.10-0b1f3a?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-0b1f3a?logo=fastapi&logoColor=white)
![Gemini](https://img.shields.io/badge/LLM-Gemini-c9962b?logo=google&logoColor=white)
![ChromaDB](https://img.shields.io/badge/Vecteurs-ChromaDB-c9962b)
![DuckDB](https://img.shields.io/badge/Logs-DuckDB-c9962b?logo=duckdb&logoColor=white)
![Cloud Run](https://img.shields.io/badge/Déploiement-Cloud%20Run-0b1f3a?logo=googlecloud&logoColor=white)

🔗 **Démo en ligne :** [Ouvrir l'application Streamlit](https://rag-reglementaire-bancaire-aqxtwttpt8ebqy99nbbcch.streamlit.app/)

<img src="docs/apercu-streamlit.png" alt="Aperçu de l'application Streamlit" width="820">

</div>

---

## En bref

Posez une question en français sur un texte réglementaire (ici le rapport BCE
sur le *credit underwriting*). L'application :

1. **retrouve** les passages les plus proches de la question dans une base vectorielle ;
2. **rédige** une réponse avec Gemini, en s'appuyant *uniquement* sur ces passages ;
3. **affiche les sources** avec leur score de proximité, pour vérifier chaque affirmation ;
4. **journalise** chaque question et sa réponse dans DuckDB (traçabilité).

## Architecture

```mermaid
flowchart LR
    PDF[📄 PDF réglementaires] -->|1_ingest.py<br/>découpage 1000 car., chevauchement 200| C[Passages]
    C -->|2_embeded.py<br/>all-MiniLM-L6-v2| V[(ChromaDB)]
    U[👤 Utilisateur] -->|question| API[4_api.py · FastAPI]
    API -->|top-k passages| V
    API -->|contexte + question| G[Gemini]
    G -->|réponse| API
    API -->|log| D[(DuckDB)]
    API -->|réponse + sources| U
```

| Fichier | Rôle |
|---|---|
| `1_ingest.py` | Lecture des PDF de `data/` et découpage en passages |
| `2_embeded.py` | Calcul des embeddings et création de la collection ChromaDB |
| `3_rag.py` | Version en ligne de commande du pipeline (test rapide) |
| `4_api.py` | API FastAPI + interface web |
| `static/index.html` | Interface web de l'API (HTML/CSS/JS sans dépendance) — [aperçu](docs/apercu.png) |
| `streamlit_app.py`, `assets/style.css`, `.streamlit/` | Version Streamlit (démo en ligne), même charte que le projet CRM_churn |
| `Dockerfile`, `.github/workflows/deploy.yml` | Image Docker et déploiement continu sur Google Cloud Run |

## Démarrage rapide

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "GEMINI_API_KEY=votre_cle" > .env

python 2_embeded.py          # (ré)indexe les PDF de data/
uvicorn 4_api:app --reload   # puis ouvrir http://localhost:8000
```

Avec Docker :

```bash
docker build -t rag-bce .
docker run -p 8080:8080 -e GEMINI_API_KEY=votre_cle rag-bce   # http://localhost:8080
```

## Version Streamlit

En local :

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # puis renseigner la clé
streamlit run streamlit_app.py
```

Sur **Streamlit Community Cloud** ([share.streamlit.io](https://share.streamlit.io)) :

1. *Create app* → choisir ce dépôt, la branche et le fichier `streamlit_app.py` ;
2. *Advanced settings* → Python 3.10 à 3.12, et dans **Secrets** : `GEMINI_API_KEY = "…"` ;
3. *Deploy*. Le premier démarrage est long (installation de PyTorch et téléchargement du modèle d'embeddings).

> Sur Streamlit Cloud, le disque n'est pas persistant : l'historique DuckDB repart de la
> version du dépôt à chaque redémarrage de l'application.

## API

| Méthode | Route | Description |
|---|---|---|
| `GET` | `/` | Interface web |
| `POST` | `/ask` | Pose une question → réponse, sources, durée |
| `GET` | `/historique?limite=20` | Dernières questions journalisées |
| `GET` | `/health` | État du service et nombre de passages indexés |
| `GET` | `/docs` | Documentation interactive (Swagger) |

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Quels portefeuilles sont couverts par l exercice ?", "n_sources": 3}'
```

```json
{
  "question": "…",
  "reponse": "…",
  "statut": "succès",
  "sources": [{ "id": "chunk_12", "extrait": "…", "pertinence": 0.71 }],
  "modele": "gemini-3.5-flash-lite",
  "duree_ms": 2340
}
```

## Ajouter des documents

Déposez de nouveaux PDF dans `data/`, puis relancez `python 2_embeded.py` :
la collection est reconstruite entièrement.

## Limites

- Les réponses sont générées par IA : vérifiez toujours les extraits sources.
- Le découpage est fait par nombre de caractères, sans tenir compte des pages ni des sections.
