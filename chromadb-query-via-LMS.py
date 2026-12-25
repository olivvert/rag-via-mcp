#!/usr/bin/env python3.14
# python3.14
# -*- coding: utf-8 -*-

"""
FastMCP server that encodes a question using all-MiniLM-L6-v2,
queries a local ChromaDB collection, and generates a response via LM Studio.
"""

import json
import requests
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
from fastmcp import FastMCP
import sys
import os #new
import re #new


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
CHROMA_ROOT = Path("/Users/me/dossier-chromadb")
COL_NAME = "register"
LM_ENDPOINT = "http://127.0.0.1:1234/v1/chat/completions"
EMBED_MODEL = "all-MiniLM-L6-v2"
CHAT_MODEL = "mistralai/magistral-small-2509"
TIMEOUT_SEC = 400

# Initialisation du modèle d'embedding local ; embedder = SentenceTransformer(EMBED_MODEL)
MODEL_FILENAME = re.sub(r"[^a-zA-Z0-9_\-]", "-", EMBED_MODEL)  # ex: all-MiniLM-L6-v2
LOCAL_MODEL_DIR = Path(os.environ.get("LOCAL_MODEL_DIR", Path.home() / "models")) / MODEL_FILENAME

_embedder = None

def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        # Vérifier que le modèle existe
        if not LOCAL_MODEL_DIR.is_dir():
            raise RuntimeError(f"Modèle local non trouvé : {LOCAL_MODEL_DIR}."
                               " Exécutez d'abord :"
                               f" python3 -c \"from sentence_transformers import SentenceTransformer;"
                               f" SentenceTransformer('{EMBED_MODEL}').save('{LOCAL_MODEL_DIR}')\"")
        # Charger en mode lecture seule
        _embedder = SentenceTransformer(str(LOCAL_MODEL_DIR), local_files_only=True)
    return _embedder

# ----------------------------------------------------------------------
# Fonctions auxiliaires (modifiées pour utiliser le modèle local)
# ----------------------------------------------------------------------
def encode_question(question: str) -> list[float]:
    """Encode une question via le modèle local all-MiniLM-L6-v2."""
    return get_embedder().encode(question).tolist()
#    return embedder.encode(question).tolist()

def query_chroma_raw(question_embedding: list[float], n_results: int = 5) -> dict:
    """Interroge la collection ChromaDB et renvoie les résultats bruts."""
    client = chromadb.PersistentClient(path=str(CHROMA_ROOT))
    collection = client.get_collection(name=COL_NAME)

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )
    return {
        "documents": results["documents"][0],
        "metadatas": results["metadatas"][0],
        "distances": results["distances"][0],
    }

def build_prompt(question: str, query_results: dict) -> str:
    """Construit le prompt à envoyer à LM Studio en incluant le contexte."""
    context_parts = []
    for doc, meta in zip(query_results["documents"], query_results["metadatas"]):
        source_info = f"[source_file – p.{meta['approx_page']}]"
        context_parts.append(f"{source_info} {doc}")

    context = "\n\n".join(context_parts)

    return f"""Réponds à la question suivante en utilisant uniquement les
informations fournies dans le contexte ci-dessous.

Question : {question}

Contexte :
{context}

Réponse :"""

def get_chat_response(prompt: str) -> str:
    """Envoie le prompt à LM Studio et renvoie la réponse textuelle."""
    payload = {
        "model": CHAT_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.7,
        "max_tokens": 350,
    }
    resp = requests.post(
        LM_ENDPOINT,
        headers={"Content-Type": "application/json"},
        data=json.dumps(payload),
        timeout=TIMEOUT_SEC,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]

def generate_bibliography(query_results: dict) -> str:
    """Crée une bibliographie à partir des métadonnées retournées."""
    sources = {
        f"{meta['source_file']} (page ~{meta['approx_page']})"
        for meta in query_results["metadatas"]
    }
    return "\n".join([f"- {s}" for s in sorted(sources)])

# ----------------------------------------------------------------------
# FastMCP wrapper
# ----------------------------------------------------------------------
mcp = FastMCP("ChromaDB_LocalEmbeddings")

@mcp.tool
def query_chromadb(question: str, n_results: int = 5) -> dict:
    """
    Encode la question avec all-MiniLM-L6-v2, interroge ChromaDB et renvoie les résultats bruts
    (documents, métadonnées, distances).
    """
    embedding = encode_question(question)
    return query_chroma_raw(embedding, n_results)

@mcp.tool
def answer_from_chroma(
    question: str,
    n_results: int = 5,
    include_biblio: bool = True,
) -> str:
    """
    Pipeline complet : encodage local → recherche → construction du prompt →
    appel du modèle de chat → (optionnel) génération de la bibliographie.
    Retourne la réponse finale sous forme de chaîne de caractères.
    """
    # 1️⃣ Encodage local
    embedding = encode_question(question)
    raw_results = query_chroma_raw(embedding, n_results)

    # 2️⃣ Construction du prompt avec le contexte
    prompt = build_prompt(question, raw_results)

    # 3️⃣ Appel du modèle de chat
    answer = get_chat_response(prompt)

    # 4️⃣ Bibliographie optionnelle
    if include_biblio:
        biblio = generate_bibliography(raw_results)
        answer = f"{answer}\n\nSources :\n{biblio}"

    return answer

# ----------------------------------------------------------------------
# Lancement du serveur FastMCP (STDIO)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("🚀 Démarrage du serveur MCP – ChromaDB ↔ LM Studio (embeddings locaux)", file=sys.stderr)
    mcp.run()
