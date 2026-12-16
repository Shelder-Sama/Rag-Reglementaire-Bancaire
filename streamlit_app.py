"""Version Streamlit du RAG réglementaire (déployable sur Streamlit Community Cloud).

Lancement local : streamlit run streamlit_app.py
"""
import os
import time
import datetime

# Streamlit Cloud peut fournir une version de sqlite trop ancienne pour ChromaDB :
# si pysqlite3-binary est installé, on l'utilise à la place.
try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import duckdb
import streamlit as st
import chromadb
from chromadb.utils import embedding_functions
from google import genai

MODELE_GEMINI = "gemini-3.5-flash-lite"
# Modèles de secours si le principal est saturé (503) ou indisponible.
# Les alias « -latest » pointent toujours vers la version Flash courante de Google.
MODELES_SECOURS = ["gemini-flash-lite-latest", "gemini-flash-latest"]
ERREURS_TEMPORAIRES = ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "overloaded", "high demand")
CHEMIN_HISTORIQUE = "./data/historique.duckdb"
SUGGESTIONS = [
    ("Périmètre", "Quels sont les principaux portefeuilles concernés par cet exercice de credit underwriting ?"),
    ("Constats", "Quelles faiblesses la BCE a-t-elle relevées dans les critères d'octroi de crédit des banques ?"),
    ("Attentes", "Quelles sont les attentes de la BCE en matière de tarification ajustée au risque ?"),
    ("Gouvernance", "Comment la BCE évalue-t-elle l'appétit pour le risque de crédit des banques ?"),
]

st.set_page_config(page_title="RAG Réglementaire · BCE", page_icon="§", layout="centered")

st.markdown("""
<style>
  .stApp { background: #faf8f3; }
  [data-testid="stSidebar"] { background: #0b1f3a; }
  [data-testid="stSidebar"] * { color: #d7deea; }
  [data-testid="stSidebar"] .stButton button {
    background: transparent; border: 0; text-align: left; justify-content: flex-start;
    padding: 6px 8px; width: 100%;
  }
  [data-testid="stSidebar"] .stButton button:hover { background: rgba(255,255,255,.07); }
  .eyebrow { display:inline-block; font-size:12px; letter-spacing:1.6px; text-transform:uppercase;
    color:#c9962b; background:#f6ecd3; padding:4px 12px; border-radius:99px; }
  h1.titre { font-family: Georgia, serif; color:#0b1f3a; font-weight:600; margin:.4em 0 .2em; }
  .sous-titre { color:#5d6779; }
  .main .stButton button { border:1px solid #e3e0d8; border-radius:14px; background:#fff;
    text-align:left; min-height:84px; }
  .main .stButton button:hover { border-color:#c9962b; color:#0b1f3a; }
  .badge { display:inline-flex; align-items:center; gap:8px; padding:5px 12px; border-radius:99px;
    background:rgba(255,255,255,.08); font-size:13px; color:#d7deea; margin:4px 0 12px; }
  .pastille { width:8px; height:8px; border-radius:50%; background:#4fc38a; box-shadow:0 0 0 3px rgba(79,195,138,.2); }
  [data-testid="stChatInput"] textarea { color:#1c2433; }
  .source { border:1px solid #e3e0d8; border-radius:10px; padding:10px 14px; background:#fcfbf8;
    font-size:13px; color:#3c4557; margin-bottom:8px; white-space:pre-wrap; }
</style>
""", unsafe_allow_html=True)


# ---------- Ressources chargées une seule fois ----------
@st.cache_resource(show_spinner="Chargement de la base vectorielle…")
def charger_collection():
    client = chromadb.PersistentClient(path="./data/chroma")
    emb = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    return client.get_collection(name="reglementation", embedding_function=emb)


def lire_cle_gemini():
    """Relue à chaque question : une clé ajoutée dans les Secrets après le démarrage est prise en compte."""
    cle = ""
    try:
        secrets = dict(st.secrets)
        # Accepte aussi la clé rangée dans une section ([general], [gemini]…) ou en minuscules
        candidats = [secrets] + [v for v in secrets.values() if hasattr(v, "keys")]
        for bloc in candidats:
            for nom, valeur in dict(bloc).items():
                if str(nom).upper() == "GEMINI_API_KEY" and isinstance(valeur, str):
                    cle = valeur
                    break
            if cle:
                break
    except Exception:  # pas de fichier secrets.toml en local
        pass
    cle = (cle or os.getenv("GEMINI_API_KEY", "")).strip()
    if not cle:
        from dotenv import load_dotenv
        load_dotenv()
        cle = os.getenv("GEMINI_API_KEY", "").strip()
    return cle.strip('"').strip("'")


@st.cache_resource
def client_gemini(cle):
    return genai.Client(api_key=cle)


def journaliser(question, reponse):
    try:
        con = duckdb.connect(CHEMIN_HISTORIQUE)
        con.execute("CREATE TABLE IF NOT EXISTS logs_requetes (date_requete TIMESTAMP, question TEXT, reponse TEXT)")
        con.execute("INSERT INTO logs_requetes VALUES (?, ?, ?)", (datetime.datetime.now(), question, reponse))
        con.close()
    except Exception as e:  # la traçabilité ne doit jamais bloquer la réponse
        print("ERREUR DUCKDB :", e)


def lire_historique(limite=12):
    try:
        con = duckdb.connect(CHEMIN_HISTORIQUE)
        lignes = con.execute(
            "SELECT date_requete, question FROM logs_requetes ORDER BY date_requete DESC LIMIT ?", [limite]
        ).fetchall()
        con.close()
        return lignes
    except Exception:
        return []


def repondre(question, n_sources):
    debut = time.perf_counter()
    res = charger_collection().query(query_texts=[question], n_results=n_sources)
    docs = res["documents"][0]
    dists = (res.get("distances") or [[None] * len(docs)])[0]
    sources = [
        {"extrait": d.strip(), "pertinence": None if x is None else max(0.0, 1 - x / 2)}
        for d, x in zip(docs, dists)
    ]
    prompt = f"""Tu es un expert en réglementation bancaire européenne (BCE/EBA).
Réponds à la question en te basant UNIQUEMENT sur le contexte fourni ci-dessous.
Si la réponse n'est pas dans le contexte, dis simplement que tu ne sais pas.
Fais une réponse claire, structurée et en français (listes à puces si utile).

Contexte extrait des documents officiels :
{chr(10).join(docs)}

Question : {question}
"""
    cle = lire_cle_gemini()
    client = client_gemini(cle) if cle else None
    if client is None:
        try:
            noms = ", ".join(f"`{n}`" for n in st.secrets.keys()) or "aucun"
        except Exception:
            noms = "aucun (fichier de secrets introuvable)"
        texte = ("Clé GEMINI_API_KEY manquante : ajoutez-la dans les *Secrets* de l'application, "
                 f"sous la forme `GEMINI_API_KEY = \"votre_clé\"`. Secrets trouvés : {noms}.")
        ok = False
    else:
        texte, ok, modele = interroger_gemini(client, prompt)
    journaliser(question, texte)
    return {"reponse": texte, "ok": ok, "sources": sources, "duree": time.perf_counter() - debut,
            "modele": modele}


def interroger_gemini(client, prompt):
    """Essaie le modèle principal (avec 2 nouvelles tentatives si Google est saturé), puis les modèles de secours."""
    derniere_erreur = None
    for modele in [MODELE_GEMINI] + MODELES_SECOURS:
        tentatives = 3 if modele == MODELE_GEMINI else 1
        for essai in range(tentatives):
            try:
                return client.models.generate_content(model=modele, contents=prompt).text, True, modele
            except Exception as e:
                print(f"ERREUR GEMINI ({modele}, essai {essai + 1}) :", e)
                derniere_erreur = e
                if not any(m in str(e) for m in ERREURS_TEMPORAIRES):
                    break  # erreur non temporaire (modèle inconnu, clé refusée…) : modèle suivant
                if essai < tentatives - 1:
                    time.sleep(1.5 * (essai + 1))
    message = str(derniere_erreur)
    if any(m in message for m in ERREURS_TEMPORAIRES):
        return ("Les serveurs Gemini de Google sont saturés pour le moment (erreur 503). "
                "Réessayez dans une minute : les passages sources ci-dessous restent consultables."), False, None
    if "API key" in message or "PERMISSION_DENIED" in message or "401" in message or "403" in message:
        return "Google refuse la clé Gemini : vérifiez la valeur de GEMINI_API_KEY dans les Secrets.", False, None
    return f"Erreur API : {message}", False, None


def afficher_reponse(r):
    if r["ok"]:
        st.markdown(r["reponse"])
    else:
        st.error(r["reponse"])
    st.caption(f"{r['duree']:.1f} s" + (f" · {r['modele']}" if r.get("modele") else ""))
    if r["sources"]:
        with st.expander(f"📑 Voir les {len(r['sources'])} sources"):
            for i, s in enumerate(r["sources"], 1):
                if s["pertinence"] is not None:
                    st.progress(s["pertinence"], text=f"Extrait {i} · {round(s['pertinence'] * 100)} % de proximité")
                else:
                    st.markdown(f"**Extrait {i}**")
                st.markdown(f'<div class="source">{s["extrait"].replace("<", "&lt;")}</div>', unsafe_allow_html=True)


# ---------- Barre latérale ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
question_choisie = None

with st.sidebar:
    st.markdown("## § RAG Réglementaire")
    st.caption("Assistant de recherche sur la supervision bancaire européenne (BCE / EBA)")
    try:
        st.markdown(f'<div class="badge"><span class="pastille"></span>En ligne · '
                    f'{charger_collection().count()} passages indexés</div>', unsafe_allow_html=True)
    except Exception as e:
        st.error(f"Base vectorielle indisponible : {e}")
    n_sources = st.slider("Nombre de sources", 1, 8, 3)
    if st.button("🗑️ Nouvelle conversation"):
        st.session_state.messages = []
    st.markdown("##### Questions récentes")
    for i, (date, q) in enumerate(lire_historique()):
        if st.button(f"{q}\n\n{date:%d/%m · %H:%M}", key=f"h{i}"):
            question_choisie = q
    st.caption("Gemini · ChromaDB · DuckDB")

# ---------- Conversation ----------
if not st.session_state.messages and question_choisie is None:
    st.markdown('<span class="eyebrow">Supervision bancaire · BCE</span>', unsafe_allow_html=True)
    st.markdown('<h1 class="titre">Interrogez les textes réglementaires</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sous-titre">Chaque réponse est rédigée à partir des passages les plus pertinents '
                'des documents indexés, et ces sources restent consultables sous la réponse.</p>',
                unsafe_allow_html=True)
    cols = st.columns(2)
    for i, (etiquette, q) in enumerate(SUGGESTIONS):
        if cols[i % 2].button(f"**{etiquette}**\n\n{q}", key=f"s{i}", use_container_width=True):
            question_choisie = q

for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar="🧑‍💼" if m["role"] == "user" else "⚖️"):
        if m["role"] == "user":
            st.markdown(m["contenu"])
        else:
            afficher_reponse(m["contenu"])

saisie = st.chat_input("Posez votre question sur la réglementation…")
question = (saisie or question_choisie or "").strip()

if len(question) >= 3:
    st.session_state.messages.append({"role": "user", "contenu": question})
    with st.chat_message("user", avatar="🧑‍💼"):
        st.markdown(question)
    with st.chat_message("assistant", avatar="⚖️"):
        with st.spinner("Recherche des passages et rédaction de la réponse…"):
            r = repondre(question, n_sources)
        afficher_reponse(r)
    st.session_state.messages.append({"role": "assistant", "contenu": r})
    st.rerun()

st.caption("Les réponses sont générées par IA à partir des documents indexés : vérifiez toujours le texte source.")
