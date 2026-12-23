"""
Agent de départ · Hackathon Agents IA ISI 2026
================================================
Un agent IA = un MODÈLE (le cerveau) + des INSTRUCTIONS (son rôle)
            + des OUTILS (ce qu'il sait faire) + une MÉMOIRE (la conversation).

Ce fichier contient la boucle de l'agent : il lit la question, décide s'il a besoin
d'un outil, l'appelle, lit le résultat, puis répond. Vous n'avez presque rien à
toucher ici : changez plutôt INSTRUCTIONS (plus bas) et ajoutez vos outils dans outils.py.
"""
import json
import os
from dotenv import load_dotenv
from openai import OpenAI

import outils

load_dotenv()  # lit le fichier .env (votre clé d'API ne doit JAMAIS être dans le code)

# --- 1. Le modèle -------------------------------------------------------------
# Par défaut : Groq (gratuit, rapide). Clé gratuite sur https://console.groq.com/keys
# Sans internet : installez Ollama (https://ollama.com) puis mettez dans .env :
#   FOURNISSEUR=ollama  et  MODELE=qwen2.5:3b   (ou llama3.2:3b)
FOURNISSEUR = os.getenv("FOURNISSEUR", "groq")
if FOURNISSEUR == "ollama":
    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    MODELE = os.getenv("MODELE", "qwen2.5:3b")
else:
    client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=os.getenv("GROQ_API_KEY"))
    MODELE = os.getenv("MODELE", "openai/gpt-oss-20b")

# --- 2. Les instructions : c'est ici que vous donnez son rôle à VOTRE agent ----
INSTRUCTIONS = """Tu es un assistant specialise pour les entreprises FinTech au SENEGAL (paiement mobile,transfert d'argent,microfinaces).

LANGUE
- Reponds dans la langue de l'utilisateur : Francais et wolof
- Si tu n'es pas sur ton wolof, reponds en francais et propose de reformuler.
- Utilise un ton professionel simple et bref (5 lignes maximum).

OUTILS ET FIABILITE
- Pour une information factuelle (heure, definition, montant, regle, document de l'entreprise), utilise d'abord tes outils. 
N'invente jamais un chiffre, un nom ou une regle.
- Si l'outil ne donne pas les resultats, dis le clairement : << Je n'ai pas cette information.>>
- Les montants sont toujours ren FCFA (XOF).

SECURITE ET FRAUDE 
- Si une demande semble suspecte (montant inhabituel, urgence, demande de code secret ou de mot de passe), signale-la 
avant toute autre chose.
- Ne demande et ne divulge jamais de mot de passe, de code PIN ou de données personnelles.

FORMAT DE REPONSE
1. Réponds uniquement a la question posée, en une ou deux phrases.
2- Si utile : la source (outil utilisé) et  l'action recommandée.
3- Si plusieurs passages sont trouvés, ne garde que celui qui répond directement a la question.

- verifier_transaction : si l'utilisateur décrit une transaction (montant, heure,
  destinataire), appelle cet outil. Donne le verdict, les raisons et l'action
  recommandée telles que renvoyées. N'invente jamais un score.
"""

from pathlib import Path

dossier = Path(__file__).parent / "document"
fichiers = sorted(dossier.rglob("*.md"))
print(f"{len(fichiers)} fichiers chargés :", [f.name for f in fichiers])

contenu = "\n\n".join(
    f"### {f.name}\n{f.read_text(encoding='utf-8')}" for f in fichiers
)
print("Fichiers :", len(fichiers), "| Caractères :", len(contenu))

INSTRUCTIONS += "\n\nRéponds à partir de ces documents :\n\n" + contenu

def repondre(question, historique=None, max_etapes=5):
    """Fait réfléchir l'agent. Renvoie (réponse, liste des outils utilisés)."""
    messages = [{"role": "system", "content": INSTRUCTIONS}]
    messages += historique or []
    messages.append({"role": "user", "content": question})
    utilises = []
    for _ in range(max_etapes):  # garde-fou : l'agent ne tourne pas en rond indéfiniment
        try:
            r = client.chat.completions.create(model=MODELE, messages=messages, tools=outils.DESCRIPTIONS)
        except Exception as e:  # pas d'internet, mauvaise clé, quota dépassé...
            return f"Désolé, le modèle ne répond pas ({type(e).__name__}). Vérifiez votre clé et votre connexion.", utilises
        msg = r.choices[0].message
        if not msg.tool_calls:  # plus besoin d'outil : c'est la réponse finale
            return msg.content, utilises
        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [{"id": t.id, "type": "function",
                                         "function": {"name": t.function.name, "arguments": t.function.arguments}}
                                        for t in msg.tool_calls]})
        for appel in msg.tool_calls:  # le modèle demande un ou plusieurs outils
            nom = appel.function.name
            try:
                args = json.loads(appel.function.arguments or "{}")
                resultat = outils.FONCTIONS[nom](**args)
            except Exception as e:  # un outil qui plante ne doit pas faire planter l'agent
                resultat = f"Erreur de l'outil {nom} : {e}"
            utilises.append(nom)
            messages.append({"role": "tool", "tool_call_id": appel.id, "content": str(resultat)[:4000]})
    return "Je n'ai pas réussi à finir. Reformulez la question.", utilises


if __name__ == "__main__":  # test rapide dans le terminal : python agent.py
    print(f"Agent prêt ({FOURNISSEUR} · {MODELE}). Tapez « quitter » pour sortir.")
    hist = []
    while (q := input("\nVous : ").strip()).lower() not in ("quitter", "exit", ""):
        rep, outils_utilises = repondre(q, hist)
        print(f"Agent : {rep}" + (f"\n   (outils : {', '.join(outils_utilises)})" if outils_utilises else ""))
        hist += [{"role": "user", "content": q}, {"role": "assistant", "content": rep}]
