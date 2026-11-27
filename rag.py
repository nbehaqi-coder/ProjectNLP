"""
rag.py — inti RAG versi ringkas (index -> retrieval -> LLM).

Cara pakai:
    python rag.py --build                  # bangun index (sekali, ±3 menit)
    python rag.py "apa penyebab glaukoma?" # uji di terminal
"""

import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

BASE = Path(__file__).resolve().parent
load_dotenv(BASE / ".env")

DATA = Path(os.getenv("MEDQUAD_DATA_PATH", BASE.parent / "medquad.csv"))
INDEX = BASE / "index"

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
TOP_K = int(os.getenv("TOP_K", "5"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.50"))
MAX_CONTEXT = int(os.getenv("MAX_CONTEXT_CHARS", "1200"))

LLM_MODEL = os.getenv("OPENAI_MODEL", "deepseek-v4-1-flash")
LLM_BASE = os.getenv("OPENAI_BASE_URL", "https://kenari.id/v1")


# ---------------------------------------------------------------------------
# 1. BUILD INDEX
# ---------------------------------------------------------------------------
def _trim(text: str) -> str:
    """Potong di batas kalimat terdekat supaya konteks tidak terputus di tengah kata."""
    if len(text) <= MAX_CONTEXT:
        return text
    cut = text[:MAX_CONTEXT].rfind(". ")
    return text[: cut + 1] if cut > 0 else text[:MAX_CONTEXT]


def build(force: bool = False) -> None:
    if not force and (INDEX / "emb.npy").exists():
        print("Index sudah ada. Pakai --build untuk membangun ulang.")
        return

    df = pd.read_csv(DATA).dropna(subset=["question", "answer"])
    df["answer"] = df["answer"].str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df["answer"].str.len() >= 20]
    # Dedup: untuk setiap pertanyaan, simpan jawaban terpanjang.
    df = (df.assign(n=df["answer"].str.len())
            .sort_values("n", ascending=False)
            .drop_duplicates("question").drop(columns="n"))

    df["focus_area"] = df["focus_area"].fillna("")
    # Yang di-embed: topik + pertanyaan (bukan jawaban yang panjang).
    df["text"] = (df["focus_area"] + " - " + df["question"]).str.strip(" -")
    df["snippet"] = df["answer"].map(_trim)

    from sentence_transformers import SentenceTransformer

    print(f"Embedding {len(df):,} dokumen ...")
    emb = SentenceTransformer(EMBED_MODEL).encode(
        df["text"].tolist(),
        batch_size=64,
        normalize_embeddings=True,  # panjang vektor = 1 -> dot product = cosine
        show_progress_bar=True,
    ).astype("float32")

    INDEX.mkdir(exist_ok=True)
    np.save(INDEX / "emb.npy", emb)
    df[["question", "answer", "snippet", "focus_area", "source"]].to_parquet(
        INDEX / "docs.parquet"
    )
    print(f"Selesai: {len(df):,} dokumen, matriks {emb.shape}")


# ---------------------------------------------------------------------------
# 2. RETRIEVAL
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _load():
    """Muat index sekali per proses (bukan tiap pertanyaan)."""
    emb = np.load(INDEX / "emb.npy")
    docs = pd.read_parquet(INDEX / "docs.parquet").to_dict("records")
    return emb, docs


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


_STOP = set("""apa apakah yang dan atau untuk dari dengan pada adalah itu ini bagaimana
cara mengapa kenapa siapa kapan berapa bisa dapat akan tidak di ke the a an of is are
what how why when who which to in on for and or does do can be was were it this that
with about from by""".split())


def _words(text: str) -> set[str]:
    """Kata bermakna saja (buang stopword & kata sangat pendek)."""
    return {w for w in re.findall(r"[a-z0-9]+", text.lower())
            if len(w) > 2 and w not in _STOP}


def search(query: str, k: int = TOP_K) -> list[dict]:
    """Ambil k dokumen paling relevan: 0,8 * cosine + 0,2 * kemiripan kata."""
    emb, docs = _load()
    vec = _embedder().encode([query], normalize_embeddings=True)[0]
    cosine = emb @ vec  # satu operasi untuk SEMUA dokumen

    q = _words(query)
    hits = []
    for i in np.argsort(-cosine)[: k * 4]:  # ambil kandidat lebih banyak
        row = docs[int(i)]
        kw = len(q & _words(f"{row['focus_area']} {row['question']}")) / len(q) if q else 0.0
        score = 0.8 * float(cosine[i]) + 0.2 * kw
        if score >= MIN_SCORE:
            hits.append({**row, "score": round(score, 3), "cosine": round(float(cosine[i]), 3)})

    return sorted(hits, key=lambda h: h["score"], reverse=True)[:k]


# ---------------------------------------------------------------------------
# 3. JAWABAN
# ---------------------------------------------------------------------------
SYSTEM = (
    "Jawab HANYA berdasarkan KONTEKS yang diberikan. Kalau konteks tidak memuat "
    "jawabannya, katakan jujur bahwa informasinya tidak ditemukan di dataset. "
    "Jawab dalam bahasa yang sama dengan pertanyaan pengguna. Sebutkan topik "
    "(focus area) sebagai rujukan. Jangan memberi diagnosis, resep, atau dosis; "
    "sarankan konsultasi ke tenaga medis. Jawab ringkas dan terstruktur."
)


def ask(question: str, k: int = TOP_K, use_llm: bool = True) -> tuple[str, list[dict]]:
    """Kembalikan (teks jawaban, daftar sumber)."""
    hits = search(question, k)
    if not hits:
        return (
            "Informasi tidak ditemukan di dataset MedQuAD. "
            "Coba sebutkan nama penyakit atau topik yang lebih spesifik."
        ), []

    # Fallback: tanpa API key, tampilkan jawaban dataset apa adanya.
    if not use_llm or not os.getenv("OPENAI_API_KEY"):
        top = hits[0]
        return f"**{top['focus_area']}** ({top['source']})\n\n{top['answer']}", hits

    context = "\n\n".join(
        f"[{i}] {h['focus_area']} ({h['source']}): {h['snippet']}"
        for i, h in enumerate(hits, 1)
    )

    from openai import OpenAI

    client = OpenAI(base_url=LLM_BASE, api_key=os.environ["OPENAI_API_KEY"])
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0.2,
        max_tokens=700,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"KONTEKS:\n{context}\n\nPERTANYAAN:\n{question}"},
        ],
    )
    return resp.choices[0].message.content, hits


if __name__ == "__main__":
    import sys

    if "--build" in sys.argv:
        build(force=True)
    else:
        q = " ".join(sys.argv[1:]) or "apa penyebab glaukoma?"
        text, sources = ask(q)
        print(f"\nPertanyaan: {q}\n")
        for s in sources:
            print(f"  [{s['score']:.3f}] {s['focus_area']} — {s['question'][:60]}")
        print("\n" + text)
