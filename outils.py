"""
Les OUTILS de l'agent : ce qu'il sait faire en plus de parler.
Pour ajouter un outil :
  1. écrivez une fonction Python (avec des paramètres simples : texte, nombre) ;
  2. décrivez-la dans DESCRIPTIONS (le modèle lit cette description pour savoir quand l'utiliser) ;
  3. ajoutez-la dans FONCTIONS.
Idées : chercher dans vos cours, lire un fichier Excel, envoyer un SMS, consulter une API météo,
vérifier un mot de passe, analyser un journal réseau, calculer un budget...
"""
from datetime import datetime, timezone
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

import requests


def heure_dakar():
    """Renvoie la date et l'heure actuelles à Dakar."""
    jours = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
    t = datetime.now(timezone.utc)  # Dakar est à l'heure UTC toute l'année
    return f"{jours[t.weekday()]} {t:%d/%m/%Y}, {t:%H:%M}"


def wikipedia(sujet):
    """Cherche un résumé sur Wikipédia en français."""
    r = requests.get("https://fr.wikipedia.org/api/rest_v1/page/summary/" + sujet.replace(" ", "_"),
                     headers={"User-Agent": "hackathon-isi-agent/1.0"}, timeout=10)
    if r.status_code != 200:
        return f"Pas de page Wikipédia pour « {sujet} »."
    return r.json().get("extract", "Résumé vide.")

DOSSIER_DOCS = Path(__file__).parent / "documents"
_modele = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
_cache = {}


def _lire(fichier):
    """Lit un fichier texte, en UTF-8 puis en ANSI Windows si besoin."""
    for encodage in ("utf-8-sig", "cp1252"):
        try:
            return fichier.read_text(encoding=encodage)
        except UnicodeDecodeError:
            continue
    return ""


def _index():
    if not _cache:
        paras = []
        for f in sorted(DOSSIER_DOCS.glob("*")):
            if f.suffix.lower() in (".txt", ".md"):
                for p in _lire(f).split("\n\n"):
                    if p.strip():
                        paras.append((f.name, p.strip()))
        if not paras:
            return [], None  # on ne met rien en cache : on réessaiera au prochain appel
        _cache["paras"] = paras
        _cache["vecs"] = _modele.encode([t for _, t in paras], normalize_embeddings=True)
    return _cache["paras"], _cache["vecs"]


def chercher_dans_documents(mots, k=3, seuil=0.3):
    try:
        paras, vecs = _index()
        if not paras:
            return f"Aucun fichier .txt ou .md trouvé dans le dossier : {DOSSIER_DOCS}"
        q = _modele.encode([mots], normalize_embeddings=True)[0]
        scores = vecs @ q
        meilleurs = scores.argsort()[::-1][:int(k)]
        res = [f"[{paras[i][0]}] {paras[i][1]}" for i in meilleurs if scores[i] >= seuil]
        return "\n---\n".join(res) or "Rien trouvé dans les documents."
    except Exception as e:
        return f"Erreur dans chercher_dans_documents : {type(e).__name__} : {e}"

def verifier_transaction(montant, heure, nouveau_destinataire=False, nb_transferts_10min=1):
    """Applique les règles anti-fraude et renvoie un verdict."""
    try:
        h = int(str(heure).split(":")[0])
    except ValueError:
        return "Heure invalide : indique une heure entre 0 et 23."
    montant = float(montant)
    raisons = []
    score = 0

    if montant > 500000:
        raisons.append("Règle 1 : montant supérieur à 500 000 FCFA, vérification manuelle")
        score += 3
    if 0 <= h < 5 and montant > 100000:
        raisons.append("Règle 2 : transfert de nuit (00h-05h) supérieur à 100 000 FCFA")
        score += 2
    if int(nb_transferts_10min) > 5:
        raisons.append("Règle 3 : plus de 5 transferts en 10 minutes, blocage temporaire")
        score += 3
    if nouveau_destinataire and montant > 200000:
        raisons.append("Règle 4 : premier transfert supérieur à 200 000 FCFA vers un nouveau destinataire, confirmation SMS requise")
        score += 1

    if score >= 3:
        verdict, action = "SUSPECT", "Bloquer la transaction et la faire vérifier par le service conformité."
    elif score >= 1:
        verdict, action = "À VÉRIFIER", "Demander une confirmation au client avant de valider."
    else:
        verdict, action = "NORMAL", "Valider la transaction."

    if not raisons:
        raisons = ["Aucune règle anti-fraude déclenchée"]
    return f"Verdict : {verdict}\nRaisons : " + " ; ".join(raisons) + f"\nAction recommandée : {action}"


# Ce que le modèle « voit » de chaque outil (nom, rôle, paramètres)
DESCRIPTIONS = [
    {"type": "function", "function": {
        "name": "heure_dakar",
        "description": "Donne la date et l'heure actuelles à Dakar.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "wikipedia",
        "description": "Résumé Wikipédia (français) d'un sujet, d'une personne ou d'un lieu.",
        "parameters": {"type": "object",
                       "properties": {"sujet": {"type": "string", "description": "Le sujet, ex. : Dakar"}},
                       "required": ["sujet"]}}},
    {"type": "function", "function": {
        "name": "chercher_dans_documents",
        "description": "Cherche dans les documents de l'entreprise (FAQ, tarifs, règles anti-fraude, procédures, sécurité).",
        "parameters": {"type": "object",
                       "properties": {"mots": {"type": "string", "description": "Mots-clés en français"}},
                       "required": ["mots"]}}},
    {"type": "function", "function": {
        "name": "verifier_transaction",
        "description": "Analyse une transaction avec les règles anti-fraude et renvoie un verdict (NORMAL, À VÉRIFIER, SUSPECT).",
        "parameters": {"type": "object",
                       "properties": {
                           "montant": {"type": "number", "description": "Montant en FCFA"},
                           "heure": {"type": "integer", "description": "Heure de la transaction, de 0 à 23"},
                           "nouveau_destinataire": {"type": "boolean", "description": "True si premier envoi à ce destinataire"},
                           "nb_transferts_10min": {"type": "integer", "description": "Nombre de transferts des 10 dernières minutes"}},
                       "required": ["montant", "heure"]}}},
]

FONCTIONS = {
    "heure_dakar": heure_dakar,
    "wikipedia": wikipedia,
    "chercher_dans_documents": chercher_dans_documents,
    "verifier_transaction": verifier_transaction,
}