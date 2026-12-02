# MedQuAD RAG — Chatbot + Dashboard Perbandingan

Chatbot tanya-jawab kesehatan di atas dataset MedQuAD (14.978 pasangan Q&A),
dengan dashboard untuk membandingkan **model LLM** dan melihat pengaruh **RAG
vs tanpa RAG**.

```
medquad-rag-ringkas\
├─ rag.py             inti: index, retrieval, jawaban, info dataset
├─ app.py             dashboard: sidebar + chat + perbandingan model
├─ compare.py         CLI perbandingan (opsional, untuk reproduksibilitas)
├─ requirements.txt
├─ .env.example
├─ .gitignore
├─ medquad.csv        dataset (bisa juga di folder induk)
└─ index\             emb.npy + docs.parquet + meta.json
```

## Jalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

Buka `http://localhost:8501`.

## Sidebar

| Kontrol | Fungsi |
|---|---|
| **Halaman** | Pindah antara Chat dan Perbandingan |
| **Pertanyaan** | Dipakai halaman perbandingan |
| **Top-k dokumen** | Jumlah konteks yang diambil (3–10) |
| **Model untuk chat** | LLM yang menjawab di halaman Chat |
| **Mode ekstraktif** | Lewati LLM, tampilkan jawaban dataset apa adanya |
| **Model yang dibandingkan** | Multiselect untuk halaman perbandingan |
| **Hapus semua hasil** | Reset chat & hasil perbandingan |

## Halaman Chat

Jawaban langsung dari model. Tanpa panel skor atau daftar sumber — hanya isi
jawabannya.

### Tanya daftar penyakit

Pertanyaan seperti *"penyakit apa saja yang ada di dataset?"* dijawab langsung
dari metadata dataset (tanpa retrieval, tanpa LLM), karena retrieval hanya
mencari kemiripan kalimat dan tidak bisa menghitung daftar.

Contoh yang dikenali:

- "penyakit apa saja yang ada di dataset?"
- "daftar topik"
- "berapa banyak penyakit di dataset ini?"
- "list diseases in the dataset"

Jawabannya berisi: jumlah dokumen, jumlah topik unik, 9 sumber NIH, dan 40
topik dengan pertanyaan terbanyak.

## Halaman Perbandingan Model

1. Retrieval dijalankan **sekali** untuk pertanyaan di sidebar.
2. Setiap model diuji **dua kali**: **RAG** (dengan konteks) dan **tanpa RAG**
   (mengandalkan pengetahuan bawaan model).
3. Hasil tampil di halaman:
   - tabel metrik (model, mode, detik, karakter, relevansi, status)
   - grafik batang waktu respons
   - jawaban RAG vs tanpa RAG berdampingan

> "Pretrained" di sini dipraktikkan sebagai **model tanpa konteks** (zero-shot).
> Membandingkan checkpoint pretrained berbeda butuh bobot miliaran parameter
> yang tidak muat di laptop ini; versi tanpa konteks menunjukkan efek yang sama:
> jawaban tidak lagi terikat pada dokumen.

### Contoh hasil (pertanyaan "apa penyebab glaukoma?")

| Model | Mode | Waktu | Panjang | Relevansi |
|---|---|---|---|---|
| `solar-mini4:free` | RAG | 6,5 s | 832 char | **0,716** |
| `solar-mini4:free` | tanpa RAG | 3,5 s | 873 char | 0,681 |

Mode RAG menjawab *"konteks tidak menjelaskan penyebab spesifik, hanya faktor
risiko"*. Mode tanpa RAG menambah klaim dari pengetahuan umum yang tidak ada di
dokumen — lebih percaya diri, tapi tidak bisa ditelusuri.

## Metrik

| Metrik | Arti | Catatan |
|---|---|---|
| `detik` | Waktu sampai jawaban lengkap | Bervariasi tergantung beban server |
| `char` | Panjang jawaban | Terlalu pendek bisa berarti model menolak |
| `relevansi` | Kemiripan makna jawaban vs konteks (0–1) | Proksi, bukan bukti bebas halusinasi |

`relevansi` memakai embedding multilingual supaya jawaban Bahasa Indonesia
("glaukoma") tetap bisa dibandingkan dengan konteks Bahasa Inggris ("glaucoma").

## Build index

```bash
python rag.py --build      # ±3 menit di CPU
```

Butuh `medquad.csv` di folder induk (`Project2_NLP\`) atau set
`MEDQUAD_DATA_PATH`. Dataset: <https://github.com/abachaa/MedQuAD>.

## CLI (opsional)

```bash
python compare.py
python compare.py "apa itu asma?"
python compare.py --out hasil.csv      # opsional, kalau perlu file
```

## Catatan

- `.env` berisi API key — tidak ikut di-commit.
- `index/` diabaikan Git (bisa dibangun ulang).
- Informasi bersifat edukatif, bukan pengganti konsultasi medis.
