import json
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

BASE = Path(__file__).resolve().parent
load_dotenv(BASE / ".env")

DATA = Path(os.getenv("MEDQUAD_DATA_PATH", BASE / "medquad.csv"))
INDEX = BASE / "index"

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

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


def _prepare_corpus() -> pd.DataFrame:
    """Baca + bersihkan + dedup."""
    df = pd.read_csv(DATA).dropna(subset=["question", "answer"])
    df["answer"] = df["answer"].str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df["answer"].str.len() >= 20]
    df = (df.assign(n=df["answer"].str.len())
            .sort_values("n", ascending=False)
            .drop_duplicates("question").drop(columns="n")
            .reset_index(drop=True))

    df["focus_area"] = df["focus_area"].fillna("")
    df["text"] = (df["focus_area"] + " - " + df["question"]).str.strip(" -")
    df["snippet"] = df["answer"].map(_trim)
    return df


def build(force: bool = False) -> None:
    if not force and (INDEX / "emb.npy").exists():
        print("Index sudah ada. Pakai --build untuk membangun ulang.")
        return

    from sentence_transformers import SentenceTransformer

    df = _prepare_corpus()
    print(f"Embedding {len(df):,} dokumen ...")

    model = SentenceTransformer(EMBED_MODEL)
    emb = model.encode(
        df["text"].tolist(),
        batch_size=64,
        normalize_embeddings=True,  # panjang vektor = 1 -> dot product = cosine
        show_progress_bar=True,
    ).astype("float32")

    INDEX.mkdir(parents=True, exist_ok=True)
    np.save(INDEX / "emb.npy", emb)
    df[["question", "answer", "snippet", "focus_area", "source"]].to_parquet(
        INDEX / "docs.parquet"
    )
    (INDEX / "meta.json").write_text(json.dumps({
        "embed_model": EMBED_MODEL,
        "dim": int(emb.shape[1]),
        "num_docs": int(emb.shape[0]),
    }, indent=2))
    print(f"Selesai: {emb.shape[0]:,} dokumen, dimensi {emb.shape[1]}")


# ---------------------------------------------------------------------------
# 2. RETRIEVAL
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _load():
    """Muat index + metadata sekali per proses."""
    if not (INDEX / "emb.npy").exists():
        build()
    emb = np.load(INDEX / "emb.npy")
    docs = pd.read_parquet(INDEX / "docs.parquet").to_dict("records")
    meta = json.loads((INDEX / "meta.json").read_text())
    return emb, docs, meta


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
    emb, docs, _ = _load()
    vec = _embedder().encode([query], normalize_embeddings=True)[0]
    cosine = emb @ vec  # satu operasi untuk SEMUA dokumen

    q = _words(query)
    hits = []
    for i in np.argsort(-cosine)[: k * 4]:  # ambil kandidat lebih banyak
        row = docs[int(i)]
        kw = len(q & _words(f"{row['focus_area']} {row['question']}")) / len(q) if q else 0.0
        score = 0.8 * float(cosine[i]) + 0.2 * kw
        if score >= MIN_SCORE:
            hits.append({**row, "score": round(score, 3)})

    return sorted(hits, key=lambda h: h["score"], reverse=True)[:k]


# ---------------------------------------------------------------------------
# 3. PERTANYAAN TENTANG ISI DATASET
# ---------------------------------------------------------------------------
# Pertanyaan seperti "penyakit apa saja yang ada di dataset?" tidak bisa
# dijawab retrieval, karena retrieval mencari kemiripan kalimat, bukan
# menghitung daftar. Jadi dideteksi lebih dulu lalu dijawab langsung.
_LIST_INTENT = re.compile(
    r"(\bdaftar\b|\blist\b"
    r"|penyakit\s+(apa\s+(saja|aja)|apa)"
    r"|apa\s+(saja|aja)\s+(penyakit|topik|kondisi)"
    r"|topik\s+(apa|yang)"
    r"|dataset\s+(ini\s+)?(isi|berisi|ada|memuat)"
    r"|berapa\s+(banyak|jumlah)\s+(penyakit|topik|dokumen|data)"
    r"|how\s+many\s+(diseases|topics|documents)"
    r"|what\s+(diseases|topics))",
    re.I,
)


def is_dataset_query(question: str) -> bool:
    return bool(_LIST_INTENT.search(question))


def dataset_summary(top: int = 40) -> str:
    """Daftar topik yang tersedia, diurutkan dari yang paling banyak Q&A-nya."""
    _, docs, meta = _load()
    topik = pd.Series([d["focus_area"] for d in docs if d["focus_area"]])
    jumlah = topik.value_counts()
    sumber = len({d["source"] for d in docs})

    daftar = "\n".join(
        f"{i}. **{nama}** ({n} pertanyaan)"
        for i, (nama, n) in enumerate(jumlah.head(top).items(), 1)
    )
    return (
        f"**Isi dataset MedQuAD**\n\n"
        f"- {meta['num_docs']:,} pasangan tanya-jawab\n"
        f"- {len(jumlah):,} topik penyakit/kondisi unik\n"
        f"- {sumber} sumber NIH\n\n"
        f"**{min(top, len(jumlah))} topik dengan pertanyaan terbanyak:**\n\n"
        f"{daftar}\n\n"
        f"Daftar lengkapnya {len(jumlah):,} topik — terlalu panjang untuk ditampilkan. "
        "Sebut saja nama penyakitnya (misalnya *asma*, *lupus*, *glaukoma*) untuk mencari jawabannya."
    )


# ---------------------------------------------------------------------------
# 4. JAWABAN
# ---------------------------------------------------------------------------
SYSTEM = (
    "Jawab HANYA berdasarkan KONTEKS yang diberikan. Kalau konteks tidak memuat "
    "jawabannya, katakan jujur bahwa informasinya tidak ditemukan di dataset. "
    "Jawab dalam bahasa yang sama dengan pertanyaan pengguna. Sebutkan topik "
    "(focus area) sebagai rujukan. Jangan memberi diagnosis, resep, atau dosis; "
    "sarankan konsultasi ke tenaga medis. Jawab ringkas dan terstruktur."
)

SYSTEM_TANPA_RAG = (
    "Anda asisten kesehatan. Jawab dari pengetahuan umum Anda sendiri, tanpa "
    "dokumen rujukan. Jawab dalam bahasa pertanyaan. Jangan memberi diagnosis "
    "atau dosis; sarankan konsultasi ke tenaga medis. Jawab ringkas."
)


def build_context(hits: list[dict]) -> str:
    """Susun dokumen menjadi blok konteks bernomor untuk prompt."""
    return "\n\n".join(
        f"[{i}] {h['focus_area']} ({h['source']}): {h['snippet']}"
        for i, h in enumerate(hits, 1)
    )


def relevansi_konteks(answer: str, hits: list[dict]) -> float:
    """
    Kemiripan makna jawaban vs konteks (0..1).

    Memakai embedding multilingual, jadi jawaban Bahasa Indonesia tetap bisa
    dibandingkan dengan konteks Bahasa Inggris. Ini proksi, bukan bukti bebas
    halusinasi: angka tinggi berarti jawaban masih membahas konteks yang sama.
    """
    if not answer or not hits:
        return 0.0
    vec = _embedder().encode([answer, build_context(hits)], normalize_embeddings=True)
    return round(float(vec[0] @ vec[1]), 3)


def generate(question: str, hits: list[dict] | None, model: str | None = None) -> str:
    """
    Minta LLM menjawab.

    hits=None  -> tanpa konteks (baseline "pretrained", mengandalkan pengetahuan
                  bawaan model). Dipakai untuk membuktikan nilai RAG.
    hits=[...] -> RAG: jawaban dibatasi pada dokumen hasil retrieval.
    """
    from openai import OpenAI

    client = OpenAI(base_url=LLM_BASE, api_key=os.environ["OPENAI_API_KEY"])
    if hits:
        system, user = SYSTEM, f"KONTEKS:\n{build_context(hits)}\n\nPERTANYAAN:\n{question}"
    else:
        system, user = SYSTEM_TANPA_RAG, question

    resp = client.chat.completions.create(
        model=model or LLM_MODEL,
        temperature=0.2,
        max_tokens=700,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
    )
    return (resp.choices[0].message.content or "").strip()


def ask(
    question: str,
    k: int = TOP_K,
    use_llm: bool = True,
    model: str | None = None,
) -> tuple[str, list[dict]]:
    """Kembalikan (teks jawaban, daftar sumber)."""
    # Pertanyaan tentang isi dataset dijawab langsung, tanpa retrieval/LLM.
    if is_dataset_query(question):
        return dataset_summary(), []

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

    return generate(question, hits, model=model), hits


if __name__ == "__main__":
    import sys

    if "--build" in sys.argv:
        build(force="--force" in sys.argv)
    else:
        q = " ".join(a for a in sys.argv[1:] if not a.startswith("--")) or "apa penyebab glaukoma?"
        text, _ = ask(q)
        print(f"\nPertanyaan: {q}\n\n{text}")
