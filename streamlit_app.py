"""Version Streamlit du RAG réglementaire (déployable sur Streamlit Community Cloud).

Lancement local : streamlit run streamlit_app.py
"""
import os
import time
import datetime
import html
from pathlib import Path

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

ROOT = Path(__file__).resolve().parent
st.set_page_config(
    page_title="RAG Réglementaire · BCE",
    page_icon=":material/gavel:",
    layout="wide",
    initial_sidebar_state="expanded",
)
# Charte commune avec CRM_churn : voir .streamlit/config.toml et assets/style.css
st.markdown(f"<style>{(ROOT / 'assets' / 'style.css').read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True)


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


def nombre_questions():
    try:
        con = duckdb.connect(CHEMIN_HISTORIQUE)
        n = con.execute("SELECT count(*) FROM logs_requetes").fetchone()[0]
        con.close()
        return n
    except Exception:
        return 0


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
        ok, modele = False, None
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


def chip(label, valeur):
    return f'<span class="chip">{label} <b>{html.escape(str(valeur))}</b></span>'


def kpi(label, valeur, sous_titre, classe=""):
    return (f'<div class="kpi"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value {classe}">{valeur}</div><div class="kpi-sub">{sous_titre}</div></div>')


def afficher_reponse(r):
    st.markdown('<div class="bot-mark"></div>', unsafe_allow_html=True)  # repère CSS de la carte réponse
    if r["ok"]:
        st.markdown(r["reponse"])
    else:
        st.markdown(f'<div class="alerte">{html.escape(r["reponse"])}</div>', unsafe_allow_html=True)
    meta = [chip("Durée", f"{r['duree']:.1f} s"), chip("Sources", len(r["sources"]))]
    if r.get("modele"):
        meta.append(chip("Modèle", r["modele"]))
    st.markdown(f'<div class="reponse-meta">{"".join(meta)}</div>', unsafe_allow_html=True)
    if r["sources"]:
        with st.expander(f"Voir les {len(r['sources'])} passages sources", icon=":material/menu_book:"):
            cartes = []
            for i, s in enumerate(r["sources"], 1):
                jauge = ""
                if s["pertinence"] is not None:
                    p = round(s["pertinence"] * 100)
                    jauge = f'<span class="jauge"><i style="width:{p}%"></i></span><span>{p} % de proximité</span>'
                cartes.append(f'<div class="source"><div class="source-tete"><b>Extrait {i}</b>{jauge}</div>'
                              f'<div class="source-texte">{html.escape(s["extrait"])}</div></div>')
            st.markdown("".join(cartes), unsafe_allow_html=True)


def executer_js(code):
    """Exécute un petit script dans la page (plusieurs fois, car Streamlit redéfile après le rendu)."""
    script = ("<script>const doc = window.parent.document;"
              "[150, 600, 1200].forEach(t => setTimeout(() => {" + code + "}, t));</script>")
    if hasattr(st, "iframe"):  # Streamlit récent
        st.iframe(script, height=1)
    else:
        import streamlit.components.v1 as components
        components.html(script, height=0)


AVATARS = {"user": ":material/person:", "assistant": ":material/gavel:"}

# ---------- Données de l'en-tête ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
question_choisie = None

try:
    nb_passages, base_ok = charger_collection().count(), True
except Exception as e:
    nb_passages, base_ok, erreur_base = 0, False, e
nb_documents = len(list((ROOT / "data").glob("*.pdf")))

# ---------- Barre latérale ----------
with st.sidebar:
    st.markdown('<div class="brand"><span class="brand-mark">§</span><div>'
                '<div class="brand-name">RAG Réglementaire</div>'
                '<div class="brand-sub">Supervision bancaire · BCE / EBA</div></div></div>',
                unsafe_allow_html=True)
    if base_ok:
        st.markdown(f'<span class="statut"><span>En ligne · <b>{nb_passages}</b> passages</span></span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="statut ko">Base vectorielle indisponible</span>', unsafe_allow_html=True)
        st.caption(str(erreur_base))

    st.markdown('<div class="nav-label">Réglages</div>', unsafe_allow_html=True)
    n_sources = st.slider("Passages consultés par question", 1, 8, 3)
    if st.button("Nouvelle conversation", icon=":material/add_comment:"):
        st.session_state.messages = []

    st.markdown('<div class="nav-label">Questions récentes</div>', unsafe_allow_html=True)
    historique = lire_historique()
    if not historique:
        st.caption("Aucune question pour l'instant.")
    for i, (date, q) in enumerate(historique):
        if st.button(f"{q}  \n*{date:%d/%m · %H:%M}*", key=f"h{i}"):
            question_choisie = q

    st.markdown('<div class="nav-label">Pipeline</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="model-box"><b>Recherche</b> · ChromaDB, embeddings all-MiniLM-L6-v2<br>'
                f'<b>Rédaction</b> · {MODELE_GEMINI}<br>'
                f'<b>Traçabilité</b> · journal DuckDB</div>', unsafe_allow_html=True)

# ---------- En-tête ----------
st.markdown(
    '<div class="header"><div>'
    '<div class="eyebrow">Supervision bancaire européenne</div>'
    '<h1 class="page-title">Interroger la <em>réglementation</em> bancaire</h1>'
    '<div class="page-sub">Chaque réponse est rédigée à partir des passages les plus proches de la question '
    'dans les documents indexés ; ces passages restent consultables sous la réponse.</div></div>'
    f'<div class="meta">{chip("Document", "BCE · Credit underwriting")}{chip("Passages", nb_passages)}'
    f'{chip("LLM", "Gemini")}</div></div>',
    unsafe_allow_html=True,
)

# ---------- Accueil ----------
if not st.session_state.messages and question_choisie is None:
    cols = st.columns(4)
    cartes = [
        kpi("Documents", nb_documents, "PDF réglementaires indexés"),
        kpi("Passages", nb_passages, "≈ 1 000 caractères chacun", "accent"),
        kpi("Questions posées", nombre_questions(), "journalisées dans DuckDB"),
        kpi("Recherche", "Sémantique", "MiniLM-L6-v2 · ChromaDB", "small"),
    ]
    for col, carte in zip(cols, cartes):
        col.markdown(carte, unsafe_allow_html=True)

    st.markdown('<div class="insight"><span class="insight-tag">Comment ça marche</span>'
                'La question est comparée aux passages des documents ; les <b>plus proches</b> sont transmis à '
                'Gemini, qui rédige une réponse <b>uniquement à partir de ces extraits</b>.</div>',
                unsafe_allow_html=True)

    # Streamlit colle la page au champ de saisie : on remonte en haut pour afficher le titre.
    executer_js("const m = doc.querySelector('.stMain'); if (m) m.scrollTo(0, 0);")
    st.markdown('<div class="section-label">Questions suggérées</div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, (etiquette, q) in enumerate(SUGGESTIONS):
        if cols[i % 2].button(f"**{etiquette}**  \n{q}", key=f"s{i}", use_container_width=True):
            question_choisie = q

# ---------- Conversation ----------
for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar=AVATARS[m["role"]]):
        if m["role"] == "user":
            st.markdown(f'<div class="question">{html.escape(m["contenu"])}</div>', unsafe_allow_html=True)
        else:
            afficher_reponse(m["contenu"])

# Après une nouvelle réponse : amener la dernière question en haut de l'écran pour lire la réponse en entier
if st.session_state.pop("defiler", False):
    executer_js("const q = doc.querySelectorAll('[data-testid=\"stChatMessage\"]');"
                "if (q.length >= 2) q[q.length - 2].scrollIntoView({block: 'start', behavior: 'smooth'});")

saisie = st.chat_input("Posez votre question sur la réglementation…")
question = (saisie or question_choisie or "").strip()

if len(question) >= 3:
    st.session_state.messages.append({"role": "user", "contenu": question})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(f'<div class="question">{html.escape(question)}</div>', unsafe_allow_html=True)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.spinner("Recherche des passages et rédaction de la réponse…"):
            r = repondre(question, n_sources)
        afficher_reponse(r)
    st.session_state.messages.append({"role": "assistant", "contenu": r})
    st.session_state.defiler = True
    st.rerun()

st.markdown('<div class="footer">Réponses générées par IA à partir des documents indexés : vérifiez toujours '
            'le texte source. · <code>Gemini</code> · <code>ChromaDB</code> · <code>DuckDB</code></div>',
            unsafe_allow_html=True)
