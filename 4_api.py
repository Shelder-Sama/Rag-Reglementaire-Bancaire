import os
import time
import datetime
from pathlib import Path

import duckdb
from dotenv import load_dotenv
import chromadb
from chromadb.utils import embedding_functions
from google import genai
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Chargement des variables (nettoyage des espaces éventuels autour de la clé)
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY", "").strip()
client_gemini = genai.Client(api_key=api_key)

MODELE_GEMINI = "gemini-3.5-flash-lite"
CHEMIN_HISTORIQUE = "./data/historique.duckdb"
DOSSIER_STATIC = Path(__file__).parent / "static"

# Initialisation globale de ChromaDB (chargé une seule fois au démarrage)
client_chroma = chromadb.PersistentClient(path="./data/chroma")
modele_embeddings = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
collection = client_chroma.get_collection(name="reglementation", embedding_function=modele_embeddings)

# Initialisation de l'API
app = FastAPI(
    title="API RAG - Réglementation Bancaire BCE",
    description="Moteur de recherche sémantique basé sur Gemini et ChromaDB.",
    version="1.1.0",
)
app.mount("/static", StaticFiles(directory=DOSSIER_STATIC), name="static")


# Format attendu par l'API
class RequeteUtilisateur(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    n_sources: int = Field(3, ge=1, le=8)


def journaliser(question, reponse):
    """Traçabilité : chaque question et sa réponse sont enregistrées dans DuckDB."""
    connexion = duckdb.connect(CHEMIN_HISTORIQUE)
    try:
        connexion.execute("""
            CREATE TABLE IF NOT EXISTS logs_requetes (
                date_requete TIMESTAMP,
                question TEXT,
                reponse TEXT
            )
        """)
        connexion.execute(
            "INSERT INTO logs_requetes (date_requete, question, reponse) VALUES (?, ?, ?)",
            (datetime.datetime.now(), question, reponse),
        )
    finally:
        connexion.close()


# Interface web
@app.get("/", include_in_schema=False)
def accueil():
    return FileResponse(DOSSIER_STATIC / "index.html")


@app.get("/health")
def sante():
    return {"statut": "ok", "passages_indexes": collection.count(), "modele": MODELE_GEMINI}


# Route principale /ask
@app.post("/ask")
def poser_question_api(requete: RequeteUtilisateur):
    debut = time.perf_counter()
    question_posee = requete.question.strip()

    # 1. Recherche vectorielle (ChromaDB)
    resultats = collection.query(query_texts=[question_posee], n_results=requete.n_sources)
    documents = resultats["documents"][0]
    ids = resultats["ids"][0]
    distances = (resultats.get("distances") or [[None] * len(documents)])[0]
    contexte = "\n\n---\n\n".join(documents)

    sources = [
        {
            "id": id_,
            "extrait": doc.strip(),
            # Distance L2 au carré entre vecteurs normalisés (0 à 4) -> proximité entre 0 et 1
            "pertinence": None if dist is None else round(max(0.0, 1 - dist / 2), 3),
        }
        for id_, doc, dist in zip(ids, documents, distances)
    ]

    # 2. Prompt pour l'IA
    prompt = f"""Tu es un expert en réglementation bancaire européenne (BCE/EBA).
Réponds à la question en te basant UNIQUEMENT sur le contexte fourni ci-dessous.
Si la réponse n'est pas dans le contexte, dis simplement que tu ne sais pas.
Fais une réponse claire, structurée et en français (listes à puces si utile).

Contexte extrait des documents officiels :
{contexte}

Question : {question_posee}
"""

    # 3. Interrogation de Gemini
    try:
        reponse = client_gemini.models.generate_content(model=MODELE_GEMINI, contents=prompt)
        texte_final = reponse.text
        statut = "succès"
    except Exception as e:
        print("ERREUR GEMINI :", e)
        texte_final = f"Erreur API : {str(e)}"
        statut = "erreur"

    # 4. Traçabilité (DuckDB)
    journaliser(question_posee, texte_final)

    # 5. Réponse de l'API
    return {
        "question": question_posee,
        "reponse": texte_final,
        "statut": statut,
        "sources": sources,
        "modele": MODELE_GEMINI,
        "duree_ms": round((time.perf_counter() - debut) * 1000),
    }


@app.get("/historique")
def historique(limite: int = 20):
    """Dernières questions posées (journal DuckDB)."""
    limite = max(1, min(limite, 100))
    connexion = duckdb.connect(CHEMIN_HISTORIQUE)
    try:
        lignes = connexion.execute(
            "SELECT date_requete, question, reponse FROM logs_requetes "
            "ORDER BY date_requete DESC LIMIT ?",
            [limite],
        ).fetchall()
    except duckdb.CatalogException:
        lignes = []
    finally:
        connexion.close()
    return [
        {"date": d.isoformat(timespec="seconds"), "question": q, "reponse": r}
        for d, q, r in lignes
    ]
