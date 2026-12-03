import os
import time
import pandas as pd
import streamlit as st

# Sinkronkan Streamlit Cloud secrets ke environment sebelum modul rag dimuat.
if st.runtime.exists():
    try:
        for _k, _v in st.secrets.items():
            if isinstance(_v, (str, int, float, bool)):
                os.environ.setdefault(_k, str(_v))
    except Exception:
        pass

import rag
from rag import (LLM_MODEL, TOP_K, ask, dataset_summary, generate,
                 is_dataset_query, relevansi_konteks, search)

MODEL_OPTIONS = [
    "deepseek-v4-1-flash",
    "glm-5-3-flash",
    "solar-mini4:free",
    "gemini-3-8-flash",
    "qwen3-8-flash",
]

st.set_page_config(page_title="MedQuAD RAG Dashboard", page_icon="🩺", layout="wide")

# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("🧪 Panel Uji")

    halaman = st.radio(
        "Halaman", ["💬 Chat", "📊 Perbandingan"], horizontal=False
    )

    st.divider()
    pertanyaan = st.text_area(
        "Pertanyaan untuk perbandingan",
        value="apa penyebab glaukoma?",
        height=90,
    )

    st.subheader("Setelan")
    k = st.slider("Top-k dokumen", 3, 10, TOP_K)
    model_chat = st.selectbox(
        "Model untuk chat", MODEL_OPTIONS,
        index=MODEL_OPTIONS.index(LLM_MODEL) if LLM_MODEL in MODEL_OPTIONS else 0,
    )
    ekstraktif = st.toggle("Chat: mode ekstraktif (tanpa LLM)")

    st.divider()
    model_banding = st.multiselect(
        "Model yang dibandingkan", MODEL_OPTIONS, default=MODEL_OPTIONS[:3]
    )

    st.divider()
    if st.button("🗑️ Hapus semua hasil", width="stretch"):
        for key in ("msg", "cmp"):
            st.session_state.pop(key, None)

    if not rag.os.getenv("OPENAI_API_KEY"):
        st.warning("`OPENAI_API_KEY` kosong — perbandingan LLM tidak bisa jalan.")


st.title("🩺 MedQuAD RAG Dashboard")
st.caption(f"MIN_SCORE {rag.MIN_SCORE} · endpoint {rag.LLM_BASE}")


# ---------------------------------------------------------------------------
# HALAMAN 1 - CHAT
# ---------------------------------------------------------------------------
if halaman == "💬 Chat":
    if "msg" not in st.session_state:
        st.session_state.msg = []

    for m in st.session_state.msg:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    # chat_input di level atas -> menempel di bawah, urutan selalu benar.
    if q := st.chat_input("Contoh: apa penyebab glaukoma?"):
        with st.chat_message("user"):
            st.markdown(q)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Mencari konteks..."):
                    teks, _ = ask(q, k, use_llm=not ekstraktif, model=model_chat)
            except Exception as exc:
                teks = f"⚠️ `{type(exc).__name__}: {exc}`"
            st.markdown(teks)

        st.session_state.msg.extend([
            {"role": "user", "content": q},
            {"role": "assistant", "content": teks},
        ])


# ---------------------------------------------------------------------------
# HALAMAN 2 - PERBANDINGAN MODEL
# ---------------------------------------------------------------------------
else:
    st.caption(
        "Pertanyaan diambil dari sidebar. Retrieval dijalankan sekali, lalu setiap "
        "model diuji dua kali: **dengan konteks RAG** dan **tanpa konteks** "
        "(mengandalkan pengetahuan bawaan model)."
    )

    def jalankan_perbandingan(q, models, k):
        """Satu retrieval, lalu setiap model diuji 2x: dengan RAG dan tanpa RAG."""
        hits = search(q, k)
        if not hits:
            return [], []

        rows = []
        total = len(models) * 2
        progres = st.progress(0.0, text="Memanggil model...")
        step = 0

        for model in models:
            for mode in ("RAG", "tanpa RAG"):
                t0 = time.perf_counter()
                try:
                    jawaban = generate(q, hits if mode == "RAG" else None, model=model)
                    status = "ok" if jawaban else "kosong"
                except Exception as exc:
                    jawaban, status = "", f"{type(exc).__name__}: {exc}"
                detik = time.perf_counter() - t0

                rows.append({
                    "model": model,
                    "mode": mode,
                    "detik": round(detik, 1),
                    "char": len(jawaban),
                    "relevansi": relevansi_konteks(jawaban, hits) if jawaban else 0.0,
                    "status": status,
                    "jawaban": jawaban,
                })
                step += 1
                progres.progress(step / total, text=f"{model} · {mode}")

        progres.empty()
        return hits, rows

    if is_dataset_query(pertanyaan):
        st.info("Pertanyaan tentang daftar isi dataset dijawab langsung, bukan lewat perbandingan model.")
        st.markdown(dataset_summary())
    elif not model_banding:
        st.info("Pilih minimal satu model di sidebar.")
    else:
        st.markdown(f"**Pertanyaan:** {pertanyaan}")

        if st.button("⚖️ Jalankan perbandingan", type="primary", width="stretch"):
            if not rag.os.getenv("OPENAI_API_KEY"):
                st.error("API key belum diisi.")
            else:
                hits, rows = jalankan_perbandingan(pertanyaan, model_banding, k)
                if not hits:
                    st.warning("Tidak ada konteks di atas threshold untuk pertanyaan ini.")
                else:
                    st.session_state.cmp = {"q": pertanyaan, "hits": hits, "rows": rows}

        hasil = st.session_state.get("cmp")
        if hasil and hasil["q"] == pertanyaan and hasil["rows"]:
            tabel = pd.DataFrame(hasil["rows"])
            st.dataframe(
                tabel[["model", "mode", "detik", "char", "relevansi", "status"]],
                hide_index=True, width="stretch",
            )

            st.markdown("**Waktu respons (detik)**")
            st.bar_chart(
                tabel.pivot(index="model", columns="mode", values="detik"),
                height=260,
            )

            st.markdown("**Jawaban**")
            for model in tabel["model"].unique():
                with st.expander(f"{model}", expanded=True):
                    kolom = st.columns(2)
                    for col, mode in zip(kolom, ("RAG", "tanpa RAG")):
                        baris = tabel[(tabel["model"] == model) & (tabel["mode"] == mode)].iloc[0]
                        with col:
                            st.markdown(f"**{mode}**")
                            st.caption(f"{baris['detik']} s · {baris['char']} karakter")
                            st.markdown(baris["jawaban"] or "_(kosong)_")

            with st.expander("ℹ️ Cara membaca metrik", expanded=False):
                st.markdown(
                    "- **relevansi**: kemiripan makna jawaban vs konteks (0–1). "
                    "Pada mode *tanpa RAG*, nilai lebih rendah berarti jawaban "
                    "tidak berangkat dari dokumen.\n"
                    "- **char**: panjang jawaban. Terlalu pendek bisa berarti model menolak.\n"
                    "- **detik**: waktu sampai jawaban lengkap; berubah-ubah tergantung "
                    "beban server."
                )
