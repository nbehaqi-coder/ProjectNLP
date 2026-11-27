# MedQuAD RAG — Versi Ringkas

Versi praktis dari `medquad-rag-local`: **2 file Python, 235 baris** (versi
lengkap 1.172 baris). Fitur tetap sama: retrieval hybrid, jawaban LLM, sumber
yang bisa dibuka, dan fallback tanpa API key.

```
medquad-rag-ringkas\
├─ rag.py            inti: build index, retrieval, jawaban  (184 baris)
├─ app.py            UI chat Streamlit                       (51 baris)
├─ requirements.txt
├─ .env.example
├─ .gitignore
├─ README.md
└─ index\            emb.npy + docs.parquet (sudah tersedia)
```

## Jalankan

```bash
cd medquad-rag-ringkas
pip install -r requirements.txt
streamlit run app.py
```

Buka `http://localhost:8501`.

Uji dari terminal:

```bash
python rag.py "apa penyebab glaukoma?"
```

## Konfigurasi

Isi `.env` (sudah disalin dari versi lengkap):

```bash
OPENAI_API_KEY=...
OPENAI_BASE_URL=https://kenari.id/v1
OPENAI_MODEL=deepseek-v4-1-flash
```

Tanpa `OPENAI_API_KEY`, aplikasi otomatis memakai **mode ekstraktif**.

## Index

Folder `index\` sudah terisi (disalin dari versi lengkap), jadi **tidak perlu
build ulang**. Kalau ingin membangun dari nol:

```bash
python rag.py --build      # ±3 menit di CPU
```

`rag.py` butuh `medquad.csv` di folder induk (`Project2_NLP\`). Kalau lokasinya
berbeda, set `MEDQUAD_DATA_PATH`.

## Perbedaan dengan versi lengkap

| Aspek | Lengkap | Ringkas |
|---|---|---|
| File Python | 5 | **2** |
| Baris kode | 1.172 | **235** |
| Config | `config.py` terpisah | konstanta di atas `rag.py` |
| Streaming | ya | tidak (tunggu jawaban utuh) |
| Evaluasi | `eval_retrieval.py` | tidak ada |
| Mode ekstraktif | ya | ya |
| Filter threshold | ya | ya |
| Hybrid cosine + keyword | ya | ya |

Yang dihilangkan: streaming token, panel status sidebar yang detail, skrip
evaluasi, dan pencatatan latensi. Semua yang dihapus bersifat "nice to have" —
alur inti RAG tetap utuh dan bisa dijelaskan.

## Cara membaca `rag.py`

Urutannya sengaja mengikuti alur data:

1. **Konfigurasi** (baris 1–30) — path, model, threshold.
2. **`build()`** — CSV → bersihkan → dedup → embed → simpan `index\`.
3. **`_load()` / `_embedder()`** — `@lru_cache` supaya model & index hanya
   dimuat sekali.
4. **`search()`** — embed query → `emb @ vec` → skor hybrid → filter threshold.
5. **`ask()`** — susun prompt dari top-k → LLM → kembalikan teks + sumber.

Penjelasan lengkap tiap baris ada di `..\docs\03_PENJELASAN_KODE.md`.
