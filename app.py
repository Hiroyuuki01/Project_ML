import json
import re
from collections import Counter
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer

# ==========================================
# KONFIGURASI HALAMAN & PATH
# ==========================================
st.set_page_config(
    page_title="ABSA Hotel Analytics — 3-Model Dashboard",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DEVICE = torch.device("cpu")
BASE_DIR = Path(__file__).resolve().parent
SAVED_DIR = BASE_DIR / "saved_models"
DATASET_PATH = BASE_DIR / "dataset_final.csv"

DT_PATH = SAVED_DIR / "model_dt_terbaik.joblib"
BILSTM_PATH = SAVED_DIR / "model_bilstm_terbaik.pt"
LORA_DIR = SAVED_DIR / "adapter_indobert_lora"
HEADS_PATH = LORA_DIR / "heads_7aspek.pt"

DEFAULT_ASPECTS = ["kamar", "kebersihan", "layanan", "makanan", "fasilitas", "lokasi", "harga"]
MAX_LEN = 128
ID2LABEL = {0: "none", 1: "positif", 2: "netral", 3: "negatif"}
DEFAULT_LABELS = [ID2LABEL[i] for i in range(4)]

KATA_KUNCI_ASPEK = {
    "kamar": ["kamar", "kasur", "bantal", "ac", "air panas", "kran", "tv", "lampu", "pintu", "luas", "sempit", "empuk"],
    "kebersihan": ["kebersihan", "bersih", "kotor", "bau", "rapi", "noda", "sampah", "serangga", "higienis", "berdebu", "apek"],
    "layanan": ["layanan", "pelayanan", "staf", "staff", "resepsionis", "petugas", "ramah", "lambat", "sopan", "antri", "check in"],
    "makanan": ["makanan", "sarapan", "breakfast", "menu", "restoran", "resto", "minuman", "enak", "lezat", "hambar", "varian"],
    "fasilitas": ["fasilitas", "kolam", "gym", "spa", "wifi", "parkir", "lift", "lobi", "ballroom", "suasana", "nyaman"],
    "lokasi": ["lokasi", "letak", "akses", "jarak", "strategis", "dekat", "macet", "jalan", "mall", "pusat kota"],
    "harga": ["harga", "tarif", "biaya", "mahal", "murah", "worth it", "terjangkau", "sebanding"],
}


# ==========================================
# CUSTOM CSS: PROFESIONAL & RAMAH PENGGUNA
# ==========================================
def inject_professional_ui_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }

        .block-container {
            max-width: 1080px;
            padding-top: 2rem;
            padding-bottom: 3.5rem;
        }

        h1, h2, h3 {
            color: #0F172A !important;
            font-weight: 700 !important;
            letter-spacing: -0.025em;
        }

        /* Header Banner Profesional */
        .hero-header {
            background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 100%);
            border: 1px solid #DBEAFE;
            border-radius: 16px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
        }
        .hero-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.35rem 0;
        }
        .hero-subtitle {
            font-size: 0.94rem;
            color: #475569;
            margin: 0 0 0.9rem 0;
            line-height: 1.5;
        }

        /* Chip Status Model */
        .model-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            color: #334155;
            padding: 0.3rem 0.8rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 0.45rem;
            margin-bottom: 0.25rem;
        }
        .dot-active {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background-color: #10B981;
            display: inline-block;
        }

        /* Tombol Sekunder */
        .stButton > button {
            border-radius: 10px !important;
            padding: 0.45rem 1rem !important;
            font-weight: 500 !important;
            font-size: 0.84rem !important;
            border: 1px solid #CBD5E1 !important;
            background-color: #FFFFFF !important;
            color: #334155 !important;
            transition: all 0.18s ease !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03) !important;
        }
        .stButton > button:hover {
            background-color: #F1F5F9 !important;
            border-color: #94A3B8 !important;
            color: #0F172A !important;
        }

        /* Tombol Utama */
        .stButton > button[kind="primary"],
        .stButton > button[data-testid="stBaseButton-primary"] {
            background-color: #2563EB !important;
            border: 1px solid #2563EB !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            font-size: 0.92rem !important;
            padding: 0.58rem 1.5rem !important;
            border-radius: 10px !important;
            box-shadow: 0 2px 6px rgba(37, 99, 235, 0.22) !important;
        }
        .stButton > button[kind="primary"]:hover,
        .stButton > button[data-testid="stBaseButton-primary"]:hover {
            background-color: #1D4ED8 !important;
            border-color: #1D4ED8 !important;
            transform: translateY(-1px);
            box-shadow: 0 4px 10px rgba(37, 99, 235, 0.28) !important;
        }

        /* Input Text Area */
        .stTextArea textarea {
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 12px !important;
            padding: 0.85rem 1rem !important;
            color: #0F172A !important;
            font-size: 0.95rem !important;
            line-height: 1.55 !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03) !important;
        }
        .stTextArea textarea:focus {
            border-color: #2563EB !important;
            box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.14) !important;
        }

        /* Tabs Bersih */
        .stTabs [data-baseweb="tab-list"] {
            gap: 1.25rem;
            border-bottom: 1px solid #E2E8F0;
            margin-bottom: 0.75rem;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 0.55rem 0.25rem;
            color: #64748B;
            font-weight: 600;
            font-size: 0.92rem;
        }
        .stTabs [aria-selected="true"] {
            color: #2563EB !important;
            border-bottom-color: #2563EB !important;
        }

        /* Kartu KPI Ringkasan */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.9rem;
            margin-top: 1rem;
            margin-bottom: 1rem;
        }
        .kpi-box {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1rem 1.2rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.3rem;
        }
        .kpi-value {
            font-size: 1.35rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.15rem;
        }
        .kpi-sub {
            font-size: 0.8rem;
            color: #64748B;
        }

        /* Kartu Kontainer */
        .pro-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.2rem 1.4rem;
            margin-bottom: 1.1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
        }
        .pro-card-title {
            font-size: 1rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.2rem;
        }
        .pro-card-desc {
            font-size: 0.83rem;
            color: #64748B;
            margin-bottom: 0.85rem;
        }
        .pro-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.9rem;
        }
        .pro-table th {
            text-align: left;
            padding: 0.7rem 0.8rem;
            background-color: #F8FAFC;
            color: #475569;
            font-weight: 600;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            border-bottom: 1px solid #E2E8F0;
        }
        .pro-table td {
            padding: 0.72rem 0.8rem;
            border-bottom: 1px solid #F1F5F9;
            color: #1E293B;
        }
        .pro-table tr:hover td {
            background-color: #F8FAFC;
        }
        .pro-table tr:last-child td {
            border-bottom: none;
        }

        /* Semantic Badges */
        .badge {
            display: inline-block;
            padding: 0.24rem 0.75rem;
            border-radius: 999px;
            font-size: 0.79rem;
            font-weight: 600;
            text-transform: capitalize;
        }
        .badge-positif {
            background-color: #ECFDF5;
            color: #065F46;
            border: 1px solid #A7F3D0;
        }
        .badge-negatif {
            background-color: #FEF2F2;
            color: #991B1B;
            border: 1px solid #FECACA;
        }
        .badge-netral {
            background-color: #FFFBEB;
            color: #92400E;
            border: 1px solid #FDE68A;
        }
        .badge-none {
            background-color: #F1F5F9;
            color: #64748B;
            border: 1px solid #E2E8F0;
            font-weight: 500;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==========================================
# ARSITEKTUR MODEL BiLSTM
# ==========================================
class MultiAspectBiLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_aspects: int = 7,
        num_classes: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.emb_drop = nn.Dropout(dropout)
        self.bilstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=dropout,
        )
        self.aspect_attn = nn.ModuleList(
            [nn.Linear(hidden_dim * 2, 1) for _ in range(num_aspects)]
        )
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleList(
            [nn.Linear(hidden_dim * 4, num_classes) for _ in range(num_aspects)]
        )

    def forward(self, input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        emb = self.emb_drop(self.embedding(input_ids))
        lstm_out, _ = self.bilstm(emb)
        mask_exp = mask.unsqueeze(-1)
        mean_pool = (lstm_out * mask_exp).sum(dim=1) / mask_exp.sum(dim=1).clamp(min=1e-9)

        logits_list = []
        for i in range(len(self.heads)):
            attn_scores = self.aspect_attn[i](lstm_out).squeeze(-1).masked_fill(mask == 0, -1e9)
            attn_weights = torch.softmax(attn_scores, dim=1).unsqueeze(-1)
            attn_pool = torch.sum(lstm_out * attn_weights, dim=1)
            feat = self.dropout(torch.cat([attn_pool, mean_pool], dim=1))
            logits_list.append(self.heads[i](feat))
        return torch.stack(logits_list, dim=1)


def tokenisasi_sederhana(teks: str) -> list[str]:
    return re.findall(r"\b\w+\b", str(teks).lower())


# ==========================================
# ARSITEKTUR MODEL INDOBERT + LoRA
# ==========================================
class MultiAspectIndoBERT_LoRA(nn.Module):
    def __init__(
        self,
        base_model_name: str,
        lora_dir: str | Path,
        heads_path: str | Path,
        num_aspects: int = 7,
        num_classes: int = 4,
        dropout: float = 0.25,
    ):
        super().__init__()
        base_bert = AutoModel.from_pretrained(base_model_name)
        self.bert = PeftModel.from_pretrained(base_bert, str(lora_dir))

        hidden_size = base_bert.config.hidden_size  # 768 -> hidden_size * 2 = 1536
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleList(
            [nn.Linear(hidden_size * 2, num_classes) for _ in range(num_aspects)]
        )
        heads_sd = torch.load(heads_path, map_location=DEVICE, weights_only=False)
        self.heads.load_state_dict(heads_sd)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_out = outputs.last_hidden_state[:, 0, :]
        mask_exp = attention_mask.unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
        mean_pool = torch.sum(outputs.last_hidden_state * mask_exp, 1) / mask_exp.sum(1).clamp(min=1e-9)
        combined = self.dropout(torch.cat([cls_out, mean_pool], dim=1))
        return torch.stack([head(combined) for head in self.heads], dim=1)


# ==========================================
# LOAD KETIGA MODEL (CACHED)
# ==========================================
@st.cache_resource(show_spinner="Menyiapkan model Decision Tree, BiLSTM, dan IndoBERT-LoRA...")
def load_all_models():
    dt_model = joblib.load(DT_PATH)

    bilstm_ckpt = torch.load(BILSTM_PATH, map_location=DEVICE, weights_only=False)
    bilstm_sd = bilstm_ckpt["model_state_dict"]
    vocab_kata = bilstm_ckpt["vocab_kata"]
    max_len_bilstm = int(bilstm_ckpt["max_len"])
    aspects = list(bilstm_ckpt.get("aspects", DEFAULT_ASPECTS))
    labels = [ID2LABEL[i] for i in range(4)]

    vocab_size, embed_dim = bilstm_sd["embedding.weight"].shape
    num_classes, hidden_quad = bilstm_sd["heads.0.weight"].shape
    hidden_dim = hidden_quad // 4

    bilstm_model = MultiAspectBiLSTM(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_aspects=len(aspects),
        num_classes=num_classes,
    )
    bilstm_model.load_state_dict(bilstm_sd)
    bilstm_model.to(DEVICE).eval()

    with open(LORA_DIR / "adapter_config.json", "r", encoding="utf-8") as f:
        adapter_cfg = json.load(f)
    base_model_name = adapter_cfg.get("base_model_name_or_path", "indobenchmark/indobert-base-p1")

    tok_source = str(LORA_DIR) if (LORA_DIR / "tokenizer_config.json").exists() else base_model_name
    tokenizer = AutoTokenizer.from_pretrained(tok_source)

    lora_path = "saved_models/adapter_indobert_lora" if Path("saved_models/adapter_indobert_lora").exists() else str(LORA_DIR)
    indobert_model = MultiAspectIndoBERT_LoRA(
        base_model_name=base_model_name,
        lora_dir=lora_path,
        heads_path=HEADS_PATH,
        num_aspects=len(aspects),
        num_classes=len(ID2LABEL),
    )
    indobert_model.to(DEVICE)
    indobert_model.eval()

    meta = {
        "aspects": aspects,
        "labels": labels,
        "id2label": dict(ID2LABEL),
        "vocab_kata": vocab_kata,
        "max_len_bilstm": max_len_bilstm,
        "max_len_indobert": MAX_LEN,
        "aug_bilstm": bilstm_ckpt.get("augmentasi", "-"),
        "base_bert": base_model_name,
    }
    return dt_model, bilstm_model, (tokenizer, indobert_model), meta


# ==========================================
# FUNGSI INFERENSI
# ==========================================
def _extract_clf_and_vec(obj):
    clf = obj if hasattr(obj, "predict") else None
    vec = obj if (hasattr(obj, "transform") and not hasattr(obj, "predict")) else None
    if isinstance(obj, (tuple, list)):
        for item in obj:
            if hasattr(item, "predict") and clf is None:
                clf = item
            elif hasattr(item, "transform") and not hasattr(item, "predict") and vec is None:
                vec = item
    return clf, vec


def _decode_label(val, dt_labels: list[str]) -> str:
    if isinstance(val, (int, np.integer)) and 0 <= int(val) < len(dt_labels):
        return dt_labels[int(val)]
    return str(val)


def predict_dt(dt_model, teks: str, aspects: list[str], labels: list[str]) -> list[str]:
    clf, vectorizer = _extract_clf_and_vec(dt_model)
    dt_labels = labels
    aspect_models = None

    if isinstance(dt_model, dict):
        if "labels" in dt_model:
            dt_labels = list(dt_model["labels"])
        if all(asp in dt_model for asp in aspects):
            aspect_models = dt_model
        for v in dt_model.values():
            sub_clf, sub_vec = _extract_clf_and_vec(v)
            if sub_vec is not None and vectorizer is None:
                vectorizer = sub_vec
            if sub_clf is not None and clf is None:
                clf = sub_clf
            if isinstance(v, dict) and all(asp in v for asp in aspects):
                aspect_models = v

    if aspect_models is not None:
        hasil = []
        for asp in aspects:
            asp_clf, asp_vec = _extract_clf_and_vec(aspect_models[asp])
            vec_aktif = asp_vec if asp_vec is not None else vectorizer
            X_asp = vec_aktif.transform([teks]) if vec_aktif is not None else [teks]
            val = np.array(asp_clf.predict(X_asp)).ravel()[0]
            hasil.append(_decode_label(val, dt_labels))
        return hasil

    X_input = vectorizer.transform([teks]) if vectorizer is not None else [teks]
    raw_pred = np.array(clf.predict(X_input))

    if raw_pred.ndim == 2 and raw_pred.shape[1] == len(aspects):
        return [_decode_label(val, dt_labels) for val in raw_pred[0]]

    lbl = _decode_label(raw_pred.ravel()[0], dt_labels)
    return [lbl] * len(aspects)


def _encode_teks_lstm(teks: str, vocab: dict, max_len: int):
    tokens = tokenisasi_sederhana(teks)[:max_len]
    ids = [vocab.get(t, 1) for t in tokens]
    if not ids:
        ids = [1]
    mask = [1] * len(ids)
    pad_len = max_len - len(ids)
    return (
        torch.tensor([ids + [0] * pad_len], dtype=torch.long, device=DEVICE),
        torch.tensor([mask + [0] * pad_len], dtype=torch.float32, device=DEVICE),
    )


def _cocok_kata_kunci(kl: str, kw: str) -> bool:
    if len(kw) <= 3:
        return bool(re.search(rf"\b{re.escape(kw)}\b", kl))
    return kw in kl


def _ekstrak_klausa_per_aspek(teks: str, aspects: list[str]) -> tuple[list[str], dict[str, list[str]]]:
    pola_pisah = r"(,|\btapi\b|\bnamun\b|\bpadahal\b|\bdan\b)"
    parts = re.split(pola_pisah, teks.lower())

    klausa_info: list[tuple[str, str]] = []
    konj_sebelum = ""
    for p in parts:
        p_clean = p.strip()
        if not p_clean:
            continue
        if re.fullmatch(pola_pisah, p_clean):
            konj_sebelum = p_clean
        else:
            if len(p_clean) > 3:
                klausa_info.append((konj_sebelum, p_clean))
            konj_sebelum = ""

    klausa_list = [kl for _, kl in klausa_info]
    klausa_per_aspek: dict[str, list[str]] = {asp: [] for asp in aspects}
    aspek_aktif: list[str] = []

    for konj, kl in klausa_info:
        matched = []
        for asp in aspects:
            if asp == "kamar" and (
                "kebersihan kamar" in kl
                or ("kamar mandi" in kl and any(w in kl for w in ["bau", "kotor", "berdebu", "apek"]))
            ):
                continue
            if any(_cocok_kata_kunci(kl, kw) for kw in KATA_KUNCI_ASPEK.get(asp, [])):
                matched.append(asp)

        if matched:
            for asp in matched:
                klausa_per_aspek[asp].append(kl)
            if konj == "padahal" and aspek_aktif:
                for asp in matched:
                    if asp not in aspek_aktif:
                        aspek_aktif.append(asp)
            else:
                aspek_aktif = list(matched)
        elif aspek_aktif:
            for asp in aspek_aktif:
                klausa_per_aspek[asp].append(kl)

    return klausa_list, klausa_per_aspek


def predict_bilstm_kalimat(bilstm_model, teks: str, meta: dict, gunakan_fokus_klausa: bool = True):
    aspects = meta["aspects"]
    id2label = meta["id2label"]
    vocab = meta["vocab_kata"]
    max_len = meta["max_len_bilstm"]

    ids_f, msk_f = _encode_teks_lstm(teks, vocab, max_len)
    with torch.no_grad():
        logits_f = bilstm_model(ids_f, msk_f)
        probs = torch.softmax(logits_f, dim=-1).squeeze(0).cpu().numpy()
        preds_f = np.argmax(probs, axis=-1)

    hasil = {asp: id2label[int(p)] for asp, p in zip(aspects, preds_f)}

    if gunakan_fokus_klausa:
        klausa_list, klausa_per_aspek = _ekstrak_klausa_per_aspek(teks, aspects)
        if len(klausa_list) > 1:
            for idx_asp, asp in enumerate(aspects):
                klausa_rel = klausa_per_aspek[asp]
                if 0 < len(klausa_rel) < len(klausa_list):
                    teks_fokus = ", ".join(klausa_rel) if len(klausa_rel) > 1 else klausa_rel[0]
                    ids_k, msk_k = _encode_teks_lstm(teks_fokus, vocab, max_len)
                    with torch.no_grad():
                        logits_k = bilstm_model(ids_k, msk_k)[:, idx_asp, :]
                        probs_k = torch.softmax(logits_k, dim=-1).squeeze(0).cpu().numpy()
                        pred_k_id = int(np.argmax(probs_k))
                    if id2label[pred_k_id] != "none":
                        hasil[asp] = id2label[pred_k_id]
                        probs[idx_asp] = probs_k

    return [hasil[asp] for asp in aspects], probs


def predict_indobert_lora(bert_bundle, teks: str, meta: dict, gunakan_fokus_klausa: bool = True):
    tokenizer, indobert_model = bert_bundle
    aspects = meta["aspects"]

    def _infer_probs(teks_uji: str) -> np.ndarray:
        enc = tokenizer(
            teks_uji,
            truncation=True,
            max_length=MAX_LEN,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(DEVICE)
        attention_mask = enc["attention_mask"].to(DEVICE)
        with torch.no_grad():
            logits = indobert_model(input_ids=input_ids, attention_mask=attention_mask)
            return torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    probs = _infer_probs(teks)
    preds_f = np.argmax(probs, axis=-1)
    hasil = {asp: ID2LABEL[int(p)] for asp, p in zip(aspects, preds_f)}

    if gunakan_fokus_klausa:
        klausa_list, klausa_per_aspek = _ekstrak_klausa_per_aspek(teks, aspects)
        if len(klausa_list) > 1:
            for idx_asp, asp in enumerate(aspects):
                klausa_rel = klausa_per_aspek[asp]
                if 0 < len(klausa_rel) < len(klausa_list):
                    teks_fokus = ", ".join(klausa_rel) if len(klausa_rel) > 1 else klausa_rel[0]
                    probs_k = _infer_probs(teks_fokus)[idx_asp]
                    pred_k_id = int(np.argmax(probs_k))
                    if ID2LABEL[pred_k_id] != "none":
                        hasil[asp] = ID2LABEL[pred_k_id]
                        probs[idx_asp] = probs_k

    return [hasil[asp] for asp in aspects], probs


def badge_html(label: str) -> str:
    clean = str(label).strip().lower()
    cls = clean if clean in {"positif", "negatif", "netral", "none"} else "none"
    return f'<span class="badge badge-{cls}">{clean}</span>'


# ==========================================
# ANTARMUKA PROFESIONAL + VISUALISASI GRAFIK
# ==========================================
inject_professional_ui_css()

try:
    dt_model, bilstm_model, bert_bundle, meta = load_all_models()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

st.markdown(
    f"""
    <div class="hero-header">
        <div class="hero-title">Analisis Sentimen Berbasis Aspek (ABSA Hotel)</div>
        <div class="hero-subtitle">
            Dashboard evaluasi sentimen 7 aspek layanan hotel yang membandingkan
            Decision Tree, Multi-Aspect BiLSTM, dan IndoBERT + LoRA secara interaktif.
        </div>
        <div>
            <span class="model-chip"><span class="dot-active"></span>Decision Tree</span>
            <span class="model-chip"><span class="dot-active"></span>Multi-Aspect BiLSTM ({meta['aug_bilstm']})</span>
            <span class="model-chip"><span class="dot-active"></span>IndoBERT + LoRA</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if "teks_ulasan" not in st.session_state:
    st.session_state.teks_ulasan = ""


def set_contoh(teks: str):
    st.session_state.teks_ulasan = teks


tab_uji, tab_data = st.tabs(["Uji Prediksi & Visualisasi", "Eksplorasi Dataset"])

with tab_uji:
    st.markdown(
        "<div style='font-size:0.84rem; font-weight:600; color:#475569; margin-bottom:0.4rem;'>"
        "Coba dengan contoh ulasan cepat:</div>",
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.button(
            "Kamar & Kebersihan",
            use_container_width=True,
            on_click=set_contoh,
            args=("kamarnya luas dan kasur empuk, tapi sayang kamar mandi agak bau dan staf resepsionis lambat",),
        )
    with c2:
        st.button(
            "Lokasi & Akses",
            use_container_width=True,
            on_click=set_contoh,
            args=("lokasi hotel sebenarnya strategis dekat mall, tapi akses jalan depan sering macet",),
        )
    with c3:
        st.button(
            "Layanan & Sarapan",
            use_container_width=True,
            on_click=set_contoh,
            args=("pelayanan staf ramah sekali, kebersihan kamar standar saja cukup bersih, dan sarapan enak",),
        )
    with c4:
        st.button(
            "Reset Teks",
            use_container_width=True,
            on_click=set_contoh,
            args=("",),
        )

    teks_input = st.text_area(
        "Masukkan ulasan hotel yang ingin dianalisis",
        key="teks_ulasan",
        height=115,
        label_visibility="collapsed",
        placeholder="Ketik atau tempel ulasan hotel di sini (contoh: Kamar bersih dan nyaman, sarapan enak, tapi parkir agak sempit)...",
    )

    col_btn, col_opt = st.columns([2, 3])
    with col_btn:
        jalankan = st.button("Analisis Sentimen Sekarang", type="primary", use_container_width=True)
    with col_opt:
        fokus_klausa = st.toggle(
            "Aktifkan pemecahan klausa (Clause-Focus) pada BiLSTM & IndoBERT + LoRA",
            value=True,
            help="Memisahkan klausa berdasarkan koma, 'tapi', 'namun', 'padahal', dan 'dan' agar sentimen antar-aspek tidak saling menyeret.",
        )

    if jalankan:
        if not teks_input.strip():
            st.warning("Silakan masukkan teks ulasan terlebih dahulu sebelum menjalankan analisis.")
        else:
            with st.spinner("Menganalisis sentimen pada 7 aspek..."):
                pred_dt = predict_dt(dt_model, teks_input, meta["aspects"], meta["labels"])
                pred_lstm, probs_lstm = predict_bilstm_kalimat(
                    bilstm_model, teks_input, meta, gunakan_fokus_klausa=fokus_klausa
                )
                pred_bert, probs_bert = predict_indobert_lora(
                    bert_bundle, teks_input, meta, gunakan_fokus_klausa=fokus_klausa
                )

            aspects_cap = [a.capitalize() for a in meta["aspects"]]

            # 1. KPI Ringkasan
            aspek_aktif = [p for p in pred_bert if p != "none"]
            jml_aktif = len(aspek_aktif)
            if aspek_aktif:
                top_sentimen, top_cnt = Counter(aspek_aktif).most_common(1)[0]
                sentimen_utama = top_sentimen.capitalize()
                ket_sentimen = f"Muncul pada {top_cnt} dari {jml_aktif} aspek terdeteksi"
            else:
                sentimen_utama = "Tidak Ada"
                ket_sentimen = "Tidak ada aspek spesifik yang disebut"

            sepakat = sum(1 for a, b, c in zip(pred_dt, pred_lstm, pred_bert) if a == b == c)
            persen_sepakat = round((sepakat / len(meta["aspects"])) * 100)

            st.markdown(
                f"""
                <div class="kpi-grid">
                    <div class="kpi-box">
                        <div class="kpi-label">Aspek Terdeteksi (IndoBERT)</div>
                        <div class="kpi-value">{jml_aktif} / {len(meta['aspects'])} Aspek</div>
                        <div class="kpi-sub">Aspek dengan opini eksplisit</div>
                    </div>
                    <div class="kpi-box">
                        <div class="kpi-label">Sentimen Dominan</div>
                        <div class="kpi-value">{sentimen_utama}</div>
                        <div class="kpi-sub">{ket_sentimen}</div>
                    </div>
                    <div class="kpi-box">
                        <div class="kpi-label">Konsensus 3 Model</div>
                        <div class="kpi-value">{persen_sepakat}% ({sepakat}/{len(meta['aspects'])})</div>
                        <div class="kpi-sub">Aspek dengan prediksi identik</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # 2. Bagian Visualisasi Grafik (Confidence Comparison + Sentiment Donut)
            col_chart_left, col_chart_right = st.columns([3, 2])

            with col_chart_left:
                st.markdown(
                    """
                    <div class="pro-card" style="margin-bottom:0.4rem;">
                        <div class="pro-card-title">Tingkat Keyakinan Model per Aspek</div>
                        <div class="pro-card-desc">
                            Perbandingan probabilitas kelas tertinggi antara IndoBERT + LoRA dan BiLSTM.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                conf_records = []
                for idx, asp_name in enumerate(aspects_cap):
                    conf_records.append(
                        {
                            "Aspek": asp_name,
                            "Model": "IndoBERT + LoRA",
                            "Prediksi": pred_bert[idx].capitalize(),
                            "Keyakinan": round(float(np.max(probs_bert[idx])) * 100, 1),
                        }
                    )
                    conf_records.append(
                        {
                            "Aspek": asp_name,
                            "Model": "Multi-Aspect BiLSTM",
                            "Prediksi": pred_lstm[idx].capitalize(),
                            "Keyakinan": round(float(np.max(probs_lstm[idx])) * 100, 1),
                        }
                    )
                df_conf = pd.DataFrame(conf_records)

                chart_conf = (
                    alt.Chart(df_conf)
                    .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                    .encode(
                        x=alt.X("Aspek:N", sort=aspects_cap, title=None, axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("Keyakinan:Q", scale=alt.Scale(domain=[0, 100]), title="Keyakinan (%)"),
                        xOffset="Model:N",
                        color=alt.Color(
                            "Model:N",
                            scale=alt.Scale(
                                domain=["IndoBERT + LoRA", "Multi-Aspect BiLSTM"],
                                range=["#2563EB", "#38BDF8"],
                            ),
                            legend=alt.Legend(orient="top", title=None),
                        ),
                        tooltip=[
                            alt.Tooltip("Aspek:N", title="Aspek"),
                            alt.Tooltip("Model:N", title="Model"),
                            alt.Tooltip("Prediksi:N", title="Prediksi"),
                            alt.Tooltip("Keyakinan:Q", title="Keyakinan (%)", format=".1f"),
                        ],
                    )
                    .properties(height=275)
                    .configure_view(strokeWidth=0)
                    .configure_axis(gridColor="#F1F5F9", labelColor="#475569", titleColor="#475569")
                )
                st.altair_chart(chart_conf, use_container_width=True)

            with col_chart_right:
                st.markdown(
                    """
                    <div class="pro-card" style="margin-bottom:0.4rem;">
                        <div class="pro-card-title">Proporsi Sentimen (IndoBERT)</div>
                        <div class="pro-card-desc">
                            Distribusi hasil klasifikasi di seluruh 7 aspek ulasan.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                cnt_bert = Counter([p.capitalize() for p in pred_bert])
                df_donut = pd.DataFrame(
                    [
                        {"Sentimen": s, "Jumlah": cnt_bert.get(s, 0)}
                        for s in ["Positif", "Netral", "Negatif", "None"]
                        if cnt_bert.get(s, 0) > 0
                    ]
                )
                chart_donut = (
                    alt.Chart(df_donut)
                    .mark_arc(innerRadius=55, outerRadius=92, cornerRadius=4)
                    .encode(
                        theta=alt.Theta("Jumlah:Q"),
                        color=alt.Color(
                            "Sentimen:N",
                            scale=alt.Scale(
                                domain=["Positif", "Netral", "Negatif", "None"],
                                range=["#10B981", "#F59E0B", "#EF4444", "#CBD5E1"],
                            ),
                            legend=alt.Legend(orient="bottom", title=None),
                        ),
                        tooltip=[
                            alt.Tooltip("Sentimen:N", title="Sentimen"),
                            alt.Tooltip("Jumlah:Q", title="Jumlah Aspek"),
                        ],
                    )
                    .properties(height=275)
                    .configure_view(strokeWidth=0)
                )
                st.altair_chart(chart_donut, use_container_width=True)

            # 3. Kartu Tabel Perbandingan Utama
            rows_html = []
            for asp, p_dt, p_ls, p_bt in zip(meta["aspects"], pred_dt, pred_lstm, pred_bert):
                rows_html.append(
                    f"<tr>"
                    f"<td><strong>{asp.capitalize()}</strong></td>"
                    f"<td>{badge_html(p_dt)}</td>"
                    f"<td>{badge_html(p_ls)}</td>"
                    f"<td>{badge_html(p_bt)}</td>"
                    f"</tr>"
                )

            st.markdown(
                f"""
                <div class="pro-card">
                    <div class="pro-card-title">Matriks Perbandingan Prediksi 3 Model</div>
                    <div class="pro-card-desc">
                        Rincian label sentimen per aspek dari masing-masing arsitektur model.
                    </div>
                    <table class="pro-table">
                        <thead>
                            <tr>
                                <th style="width: 25%;">Aspek Penilaian</th>
                                <th style="width: 25%;">Decision Tree</th>
                                <th style="width: 25%;">Multi-Aspect BiLSTM</th>
                                <th style="width: 25%;">IndoBERT + LoRA</th>
                            </tr>
                        </thead>
                        <tbody>
                            {''.join(rows_html)}
                        </tbody>
                    </table>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # 4. Detail Probabilitas dalam Tab Rapi
            with st.expander("Lihat Tabel Probabilitas Lengkap per Kelas"):
                sub_bert, sub_lstm = st.tabs(["IndoBERT + LoRA (7 Heads)", "Multi-Aspect BiLSTM"])
                with sub_bert:
                    df_pb = pd.DataFrame(probs_bert, columns=[l.capitalize() for l in meta["labels"]])
                    df_pb.insert(0, "Aspek", aspects_cap)
                    df_pb.insert(1, "Prediksi", [p.capitalize() for p in pred_bert])
                    st.dataframe(
                        df_pb.style.format({l.capitalize(): "{:.1%}" for l in meta["labels"]}),
                        use_container_width=True,
                        hide_index=True,
                    )
                with sub_lstm:
                    df_pl = pd.DataFrame(probs_lstm, columns=[l.capitalize() for l in meta["labels"]])
                    df_pl.insert(0, "Aspek", aspects_cap)
                    df_pl.insert(1, "Prediksi", [p.capitalize() for p in pred_lstm])
                    st.dataframe(
                        df_pl.style.format({l.capitalize(): "{:.1%}" for l in meta["labels"]}),
                        use_container_width=True,
                        hide_index=True,
                    )

with tab_data:
    if DATASET_PATH.exists():
        df_ds = pd.read_csv(DATASET_PATH)
        aspects_cap = [a.capitalize() for a in meta["aspects"]]

        dist_rows = []
        for asp in meta["aspects"]:
            if asp in df_ds.columns:
                vc = df_ds[asp].value_counts()
                dist_rows.append(
                    {
                        "Aspek": asp.capitalize(),
                        "Positif": int(vc.get("positif", 0)),
                        "Netral": int(vc.get("netral", 0)),
                        "Negatif": int(vc.get("negatif", 0)),
                        "None": int(vc.get("none", 0)),
                    }
                )
        df_dist = pd.DataFrame(dist_rows)

        col_ds_left, col_ds_right = st.columns([3, 2])
        with col_ds_left:
            st.markdown(
                f"""
                <div class="pro-card" style="margin-bottom:0.4rem;">
                    <div class="pro-card-title">Distribusi Sentimen per Aspek ({len(df_ds):,} Ulasan)</div>
                    <div class="pro-card-desc">
                        Proporsi kelas ground truth pada setiap aspek layanan hotel.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if not df_dist.empty:
                df_melt = df_dist.melt(id_vars="Aspek", var_name="Sentimen", value_name="Jumlah")
                chart_ds = (
                    alt.Chart(df_melt)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                    .encode(
                        y=alt.Y("Aspek:N", sort=aspects_cap, title=None),
                        x=alt.X("Jumlah:Q", title="Jumlah Ulasan"),
                        color=alt.Color(
                            "Sentimen:N",
                            scale=alt.Scale(
                                domain=["Positif", "Netral", "Negatif", "None"],
                                range=["#10B981", "#F59E0B", "#EF4444", "#CBD5E1"],
                            ),
                            legend=alt.Legend(orient="top", title=None),
                        ),
                        tooltip=["Aspek:N", "Sentimen:N", "Jumlah:Q"],
                    )
                    .properties(height=300)
                    .configure_view(strokeWidth=0)
                    .configure_axis(gridColor="#F1F5F9", labelColor="#475569", titleColor="#475569")
                )
                st.altair_chart(chart_ds, use_container_width=True)

        with col_ds_right:
            st.markdown(
                """
                <div class="pro-card" style="margin-bottom:0.4rem;">
                    <div class="pro-card-title">Sebaran Rating Bintang</div>
                    <div class="pro-card-desc">
                        Frekuensi skor bintang ulasan pada dataset.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if "bintang" in df_ds.columns:
                df_star = (
                    df_ds["bintang"]
                    .dropna()
                    .value_counts()
                    .sort_index()
                    .reset_index()
                )
                df_star.columns = ["Bintang", "Jumlah"]
                df_star["Bintang"] = df_star["Bintang"].astype(str) + " ★"
                chart_star = (
                    alt.Chart(df_star)
                    .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color="#2563EB")
                    .encode(
                        x=alt.X("Bintang:N", title=None, axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("Jumlah:Q", title="Jumlah Ulasan"),
                        tooltip=["Bintang:N", "Jumlah:Q"],
                    )
                    .properties(height=300)
                    .configure_view(strokeWidth=0)
                    .configure_axis(gridColor="#F1F5F9", labelColor="#475569", titleColor="#475569")
                )
                st.altair_chart(chart_star, use_container_width=True)

        if not df_dist.empty:
            st.subheader("Tabel Rekapitulasi Jumlah Label")
            st.dataframe(df_dist, use_container_width=True, hide_index=True)

        with st.expander("Tampilkan 15 sampel ulasan dari dataset"):
            cols_tampil = [c for c in ["teks"] + meta["aspects"] if c in df_ds.columns]
            st.dataframe(df_ds[cols_tampil].head(15), use_container_width=True, hide_index=True)
    else:
        st.info("File `dataset_final.csv` tidak ditemukan di direktori utama.")