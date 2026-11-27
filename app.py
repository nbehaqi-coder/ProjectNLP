"""
app.py — UI chat ringkas. Jalankan: streamlit run app.py
"""

import streamlit as st

from rag import LLM_MODEL, TOP_K, ask

st.set_page_config(page_title="MedQuAD RAG", page_icon="🩺", layout="wide")
st.title("🩺 MedQuAD RAG Chatbot")
st.caption("Jawaban diambil dari 14.978 pasangan Q&A MedQuAD, lalu dirumuskan ulang oleh LLM.")

with st.sidebar:
    k = st.slider("Jumlah dokumen (top-k)", 3, 10, TOP_K)
    ekstraktif = st.toggle("Mode ekstraktif (tanpa LLM)")
    st.caption(f"Model: `{LLM_MODEL}`")
    if st.button("🗑️ Hapus riwayat", use_container_width=True):
        st.session_state.msg = []

# Riwayat chat disimpan di session_state agar tidak hilang saat Streamlit rerun.
if "msg" not in st.session_state:
    st.session_state.msg = []


def tampilkan_sumber(sumber):
    for s in sumber:
        with st.expander(f"📚 {s['focus_area']} — skor {s['score']}"):
            st.caption(s["question"])
            st.write(s["snippet"])


for m in st.session_state.msg:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        tampilkan_sumber(m.get("sumber", []))

if q := st.chat_input("Contoh: apa penyebab glaukoma?"):
    st.session_state.msg.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Mencari konteks..."):
                teks, sumber = ask(q, k, use_llm=not ekstraktif)
        except Exception as exc:
            teks, sumber = f"⚠️ Terjadi kesalahan: `{type(exc).__name__}: {exc}`", []
        st.markdown(teks)
        tampilkan_sumber(sumber)

    st.session_state.msg.append({"role": "assistant", "content": teks, "sumber": sumber})
