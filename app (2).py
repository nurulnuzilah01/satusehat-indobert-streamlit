import re
import torch
import streamlit as st
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.set_page_config(
    page_title="Analisis Sentimen SATUSEHAT",
    page_icon="💬",
    layout="centered"
)

# Ganti USERNAME jika username Hugging Face Anda berbeda.
MODEL_ID = "nurulnuzilah01/satusehat-indobert-only"
TOKENIZER_ID = "indobenchmark/indobert-base-p1"

LABELS = {
    0: "Negatif",
    1: "Netral",
    2: "Positif"
}

NORMALIZATION = {
    "gak": "tidak",
    "ga": "tidak",
    "nggak": "tidak",
    "enggak": "tidak",
    "gk": "tidak",
    "bgt": "banget",
    "yg": "yang",
    "dgn": "dengan",
    "aja": "saja",
    "apk": "aplikasi"
}


def preprocess_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    for src, dst in NORMALIZATION.items():
        text = re.sub(rf"\b{re.escape(src)}\b", dst, text)

    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource
def load_model():
    # Tokenizer diambil dari model dasar IndoBERT.
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)

    # Bobot fine-tuning diambil dari repository Hugging Face Anda.
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)

    # Pastikan model benar-benar memiliki tiga output kelas.
    if model.config.num_labels != 3:
        raise ValueError(
            f"Model memiliki {model.config.num_labels} output, "
            "padahal aplikasi membutuhkan 3 kelas (negatif, netral, positif). "
            "Periksa kembali config.json dan bobot model di Hugging Face."
        )

    model.eval()
    model.to("cpu")
    return tokenizer, model


st.title("💬 Analisis Sentimen Ulasan SATUSEHAT")
st.write(
    "Aplikasi ini mengklasifikasikan ulasan ke dalam sentimen "
    "**negatif, netral, atau positif** menggunakan model IndoBERT Only "
    "(fine-tuning + Softmax)."
)

st.info(
    "Model yang digunakan adalah IndoBERT Only. Pada pengujian tesis, "
    "model memperoleh akurasi 81,60% dan weighted F1-score 80,14%."
)

try:
    with st.spinner("Mengunduh dan memuat model dari Hugging Face..."):
        tokenizer, model = load_model()
    st.success("Model IndoBERT berhasil dimuat dari Hugging Face.")
except Exception as e:
    st.error("Model gagal dimuat dari Hugging Face.")
    st.exception(e)
    st.markdown(
        "Periksa apakah repository model bersifat publik, "
        "MODEL_ID sudah benar, serta file config.json dan model.safetensors "
        "sudah tersedia di repository Hugging Face."
    )
    st.stop()


review = st.text_area(
    "Masukkan ulasan aplikasi SATUSEHAT",
    placeholder="Contoh: Aplikasi sering gagal login dan prosesnya lambat...",
    height=140
)

if st.button("Analisis Sentimen", type="primary", use_container_width=True):
    if not review.strip():
        st.warning("Silakan masukkan teks ulasan terlebih dahulu.")
    else:
        cleaned = preprocess_text(review)

        if not cleaned:
            st.warning(
                "Teks menjadi kosong setelah preprocessing. "
                "Masukkan ulasan yang lebih lengkap."
            )
        else:
            encoded = tokenizer(
                cleaned,
                max_length=128,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )

            with torch.no_grad():
                logits = model(**encoded).logits
                probabilities = torch.softmax(logits, dim=1)[0]

            pred_id = int(torch.argmax(probabilities).item())
            pred_label = LABELS[pred_id]

            st.subheader("Hasil klasifikasi")
            if pred_label == "Negatif":
                st.error(f"Sentimen: **{pred_label}**")
            elif pred_label == "Netral":
                st.warning(f"Sentimen: **{pred_label}**")
            else:
                st.success(f"Sentimen: **{pred_label}**")

            result = pd.DataFrame({
                "Sentimen": [LABELS[i] for i in range(3)],
                "Probabilitas": [
                    float(probabilities[i].item()) for i in range(3)
                ]
            })
            result["Persentase"] = (
                result["Probabilitas"] * 100
            ).round(2).astype(str) + "%"

            st.dataframe(
                result[["Sentimen", "Persentase"]],
                hide_index=True,
                use_container_width=True
            )

            st.caption("Teks setelah preprocessing:")
            st.write(cleaned)

st.divider()
st.caption(
    "Catatan: label pelatihan pada penelitian diturunkan dari rating "
    "(1–2 negatif, 3 netral, 4–5 positif), bukan anotasi manual isi teks. "
    "Hasil aplikasi merupakan prediksi model, bukan penilaian resmi "
    "Kementerian Kesehatan."
)
