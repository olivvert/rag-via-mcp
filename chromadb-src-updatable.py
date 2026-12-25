#!/usr/bin/env python3.14
# -*- coding: utf-8 -*-
"""
Script pour synchroniser une base ChromaDB avec un dossier contenant des milliers de fichiers PDF.
Version optimisée pour les grandes bases avec récupération par batches.
"""

import re
import sys
from pathlib import Path
from tqdm import tqdm
import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import hashlib
import time

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------
DATA_ROOT   = Path("/Users/me/Sources")             # Remplacer par chemin absolu
CHROMA_ROOT = Path("/Users/me/dossier-chromadb")    # Remplacer par chemin absolu
CHUNK_SIZE  = 350
OVERLAP     = 50
EMBED_MODEL = "all-MiniLM-L6-v2"
COL_NAME    = "register"
BATCH_SIZE  = 1000  # Taille des batches pour les opérations

# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------
def extract_text(pdf_path: Path) -> str:
    try:
        reader = PdfReader(str(pdf_path))
    except Exception as e:
        print(f"[ERROR] Impossible d’ouvrir {pdf_path.name} : {e}", file=sys.stderr)
        return ""
    txt = "\n".join(filter(None, (p.extract_text() for p in reader.pages)))
    if not txt.strip():
        print(f"[WARN] {pdf_path.name} ne contient aucun texte.", file=sys.stderr)
        return ""
    return txt

def clean_text(txt: str) -> str:
    txt = re.sub(r"\n{2,}", "\n\n", txt)
    txt = re.sub(r"\n\s*\d+\s*\n", "\n", txt)
    return "\n".join(l.strip() for l in txt.splitlines())

def chunkify(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size].strip())
        start += size - overlap
    return chunks

def get_pdf_hash(pdf_path: Path) -> str:
    """Calcule un hash du contenu PDF pour comparaison"""
    try:
        reader = PdfReader(str(pdf_path))
        text_content = "\n".join(filter(None, (p.extract_text() for p in reader.pages)))
        return hashlib.md5(text_content.encode()).hexdigest()
    except Exception as e:
        print(f"[ERROR] Impossible de hasher {pdf_path.name} : {e}", file=sys.stderr)
        return ""

# ------------------------------------------------------------
# CHARGE MODELE LOCAL
# ------------------------------------------------------------

MODEL_ROOT = Path.home() / "models"
MODEL_NAME = "all-MiniLM-L6-v2"


def find_local_model(root: Path, name: str) -> Path:
    root = root.expanduser()
    candidates = [root / name]

    if root.is_dir():
        candidates.extend(
            path for path in root.rglob(name)
            if path.is_dir() and path not in candidates
        )

    for path in candidates:
        if not path.is_dir():
            continue

        has_config = (path / "config.json").is_file()
        has_tokenizer_or_modules = any(
            (path / filename).is_file()
            for filename in (
                "modules.json",
                "tokenizer_config.json",
                "tokenizer.json",
            )
        )

        if has_config and has_tokenizer_or_modules:
            return path.resolve()

    raise FileNotFoundError(
        f"Modèle local '{name}' introuvable ou incomplet sous {root}."
    )


EMBED_MODEL = find_local_model(MODEL_ROOT, MODEL_NAME)

embedder = SentenceTransformer(
    str(EMBED_MODEL),
    model_kwargs={"local_files_only": True},
    processor_kwargs={"local_files_only": True},
)

# ------------------------------------------------------------
# 1️⃣ INITIALISER CHROMADB & EMBEDDING MODEL
# ------------------------------------------------------------
#def init_chromadb():
#    """Initialise la connexion à ChromaDB"""
#    print("🔗 Initialisation de la base ChromaDB...")
#    client = chromadb.PersistentClient(path=str(CHROMA_ROOT))
#    embedder = SentenceTransformer(EMBED_MODEL)
#    collection = client.get_or_create_collection(name=COL_NAME)
#    return collection

EMBED_BATCH_SIZE = 64  # 128 peut être essayé si la mémoire le permet


def init_chromadb():
    """Initialise ChromaDB et charge une seule fois le modèle local."""
    print("🔗 Initialisation de la base ChromaDB...")

    client = chromadb.PersistentClient(path=str(CHROMA_ROOT))
    collection = client.get_or_create_collection(COL_NAME)

    embedder = SentenceTransformer(
        model_name_or_path=str(EMBED_MODEL),
        model_kwargs={"local_files_only": True},
        processor_kwargs={"local_files_only": True},
    )

    return collection, embedder


def add_chunks(collection, embedder, ids, metadatas, documents):
    """Encode et ajoute les chunks sans charger le modèle plusieurs fois."""
    for i in range(0, len(documents), BATCH_SIZE):
        batch_ids = ids[i:i + BATCH_SIZE]
        batch_metas = metadatas[i:i + BATCH_SIZE]
        batch_docs = documents[i:i + BATCH_SIZE]

        # Encodage interne par petits lots pour limiter la mémoire utilisée
        batch_embeddings = embedder.encode(
            batch_docs,
            batch_size=EMBED_BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).tolist()

        collection.add(
            ids=batch_ids,
            documents=batch_docs,
            metadatas=batch_metas,
            embeddings=batch_embeddings,
        )

# ------------------------------------------------------------
# 2️⃣ FONCTIONS DE SYNCHRONISATION OPTIMISÉES
# ------------------------------------------------------------

def get_indexed_files(collection):
    """Récupère la liste des fichiers indexés dans ChromaDB par batches"""
    total_items = collection.count()
    print(f"📊 Récupération des métadonnées ({total_items} éléments)...")

    indexed_files = set()
    for offset in tqdm(range(0, total_items, BATCH_SIZE), desc="Progress"):
        batch = collection.get(offset=offset, limit=BATCH_SIZE)
        for meta in batch["metadatas"]:
            if "source_file" in meta:
                indexed_files.add(meta["source_file"])

    return indexed_files

def compare_directories(indexed_files):
    """Compare les fichiers dans DATA_ROOT avec ceux indexés"""
    current_pdfs = {pdf.name for pdf in DATA_ROOT.rglob("*.pdf")}

    # Fichiers à ajouter
    to_add = current_pdfs - indexed_files

    # Fichiers à supprimer
    to_remove = indexed_files - current_pdfs

    return {
        "to_add": sorted(to_add),
        "to_remove": sorted(to_remove),
        "already_indexed": sorted(current_pdfs & indexed_files)
    }

def update_collection(collection, embedder):
    """Met à jour la collection ChromaDB pour refléter DATA_ROOT"""
    start_time = time.time()

    # Récupération des fichiers indexés
    indexed_files = get_indexed_files(collection)
    comparison = compare_directories(indexed_files)

    print("\n📊 Analyse des fichiers :")
    print(f"   - À ajouter : {len(comparison['to_add'])} fichiers")
    print(f"   - À supprimer : {len(comparison['to_remove'])} fichiers")
    print(f"   - Déjà indexés : {len(comparison['already_indexed'])} fichiers")

    # Suppression des fichiers non présents
    if comparison["to_remove"]:
        print("\n🗑️ Suppression des fichiers non présents dans DATA_ROOT...")
        for filename in tqdm(comparison["to_remove"], desc="Suppression"):
            # Récupérer les IDs associés à ce fichier par batches
            results = collection.get(where={"source_file": filename})
            if results["ids"]:
                # Suppression par batches si nécessaire
                for i in range(0, len(results["ids"]), BATCH_SIZE):
                    batch_ids = results["ids"][i:i+BATCH_SIZE]
                    collection.delete(ids=batch_ids)
                print(f"   - Supprimé : {filename}")

    # Ajout des nouveaux fichiers
    if comparison["to_add"]:
        print("\n📁 Ajout des nouveaux fichiers...")
        for pdf_path in tqdm(sorted(DATA_ROOT.rglob("*.pdf")), desc="Traitement"):
            if pdf_path.name in comparison["to_add"]:
                try:
                    raw = extract_text(pdf_path)
                    if not raw:
                        continue

                    cleaned = clean_text(raw)
                    chunks = chunkify(cleaned)

                    year_match = re.search(r'(\d{4})', pdf_path.stem)
                    year = int(year_match.group(1)) if year_match else None

                    # Préparation des données pour ajout par batches
                    metas = []
                    ids = []
                    documents = []

                    for idx in range(len(chunks)):
                        approx_page = int((idx * CHUNK_SIZE) / 1000) + 1
                        metas.append({
                            "source_file": pdf_path.name,
                            "approx_page": approx_page,
                            "chunk_index": idx,
                            "year": year
                        })
                        ids.append(f"{pdf_path.stem}_c{idx}")
                        documents.append(chunks[idx])

                    # Ajout par batches
                        add_chunks(
                        collection=collection,
                        embedder=embedder,
                        ids=ids,
                        metadatas=metas,
                        documents=documents,
                        )

                    print(f"   - Ajouté : {pdf_path.name} ({len(chunks)} chunks)")

                except Exception as exc:
                    print(f"[ERROR] Problème avec {pdf_path.name} : {exc}", file=sys.stderr)
                    continue

    print(f"\n✅ Synchronisation terminée en {time.time() - start_time:.2f} secondes.")

# ------------------------------------------------------------
# 3️⃣ EXECUTION
# ------------------------------------------------------------

if __name__ == "__main__":
    print("🔍 Analyse de la base ChromaDB et du dossier DATA_ROOT...")
    collection, embedder = init_chromadb()
    update_collection(collection, embedder)

    # Vérification finale
    print("\n📋 État final :")
    indexed_files = get_indexed_files(collection)
    comparison = compare_directories(indexed_files)
    print(f"   - Fichiers dans DATA_ROOT : {len(comparison['already_indexed'] + comparison['to_add'])}")
    print(f"   - Fichiers indexés : {len(comparison['already_indexed'])}")
    print(f"   - Fichiers à jour : {len(comparison['already_indexed'])}")
