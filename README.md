# ABSA Ulasan Hotel Bintang 5 Surabaya

Repositori proyek **Aspect-Based Sentiment Analysis (ABSA)** pada ulasan tamu hotel bintang 5 di Kota Surabaya (5.000 ulasan teranotasi). Proyek ini membandingkan pendekatan *Machine Learning* (**Decision Tree**), *Deep Learning* (**BiLSTM**), dan *Transfer Learning* (**IndoBERT + LoRA**), serta disiapkan untuk integrasi dan *deployment* **Dashboard Interaktif berbasis Streamlit**.

---

## Struktur Repositori

```text
├── dataset_final.csv                  # Dataset utama (5.000 ulasan hotel bintang 5 Surabaya)
├── saved_models/                      # Model ringan siap pakai untuk dashboard (< 100 MB/file)
│   ├── model_dt_terbaik.joblib        # Model Decision Tree terbaik + ekstraktor fitur per aspek (~1,06 MB)
│   ├── model_bilstm_terbaik.pt        # Bobot model BiLSTM terbaik + kamus kosakata (~7,73 MB)
│   └── adapter_indobert_lora/         # Adapter LoRA IndoBERT (base: indobenchmark/indobert-base-p1)
│       ├── adapter_config.json        # Konfigurasi PEFT LoRA (r=8, alpha=16, query & value)
│       ├── adapter_model.safetensors  # Bobot parameter LoRA (~1,13 MB)
│       ├── heads_7aspek.pt            # Bobot 7 linear classification heads (~0,17 MB)
│       └── README.md                  # Metadata adapter PEFT
├── docs/                              # Laporan penelitian & rekap tabel eksperimen
├── Model DT.ipynb                     # Notebook pelatihan & evaluasi Decision Tree
├── Model LSTM.ipynb                   # Notebook pelatihan & evaluasi BiLSTM
├── Model IndoBERT.ipynb               # Notebook pelatihan & evaluasi IndoBERT (Full Fine-Tuning)
├── Model IndoBERT_lora.ipynb          # Notebook pelatihan & evaluasi IndoBERT (LoRA)
├── Model.ipynb                        # Eksplorasi awal & pembandingan model baseline
├── requirements.txt                   # Dependensi Python (kompatibel server CPU / Streamlit Cloud)
└── .gitignore                         # Pengecualian env, cache, & bobot model besar (> 95 MB)
```

> **Catatan:** File bobot *full fine-tuning* `saved_models/model_indobert_full.pt` (~475 MB) dikecualikan melalui `.gitignore` agar tidak melebihi batas ukuran file GitHub (100 MB). Untuk kebutuhan *deployment* dashboard di server *cloud*, gunakan adapter ringan `saved_models/adapter_indobert_lora/`.

---

## Daftar Model di `saved_models/`

| Model | Lokasi File | Ukuran | Keterangan Muat (*Load*) di Server CPU |
| :--- | :--- | :---: | :--- |
| **Decision Tree** | `saved_models/model_dt_terbaik.joblib` | ~1,06 MB | Dimuat dengan `joblib.load()`; berisi pasangan `(vectorizer, classifier)` untuk tiap aspek. |
| **BiLSTM** | `saved_models/model_bilstm_terbaik.pt` | ~7,73 MB | Dimuat dengan `torch.load(..., map_location="cpu")`; berisi `model_state_dict`, `vocab_kata`, dan `max_len`. |
| **IndoBERT (LoRA)** | `saved_models/adapter_indobert_lora/` | ~1,31 MB | Base model `indobenchmark/indobert-base-p1` digabung adapter PEFT LoRA + bobot klasifikasi `heads_7aspek.pt` (`cls_out` + `mean_pooling`). |

---

## Arsitektur Tugas ABSA (7 Aspek × 4 Kelas Sentimen)

Setiap teks ulasan diklasifikasikan secara simultan ke dalam **7 aspek layanan hotel**:

1. **`kamar`** — Kenyamanan ruangan, kasur, bantal, AC, pencahayaan, dan fasilitas dalam kamar.
2. **`kebersihan`** — Kebersihan kamar tidur, kamar mandi/toilet, handuk, kerapian, dan aroma ruangan.
3. **`layanan`** — Keramahan staf, kecepatan resepsionis (*check-in*/*check-out*), *bellboy*, dan petugas keamanan.
4. **`makanan`** — Kualitas rasa sarapan (*breakfast*), variasi menu restoran, dan kesegaran hidangan.
5. **`fasilitas`** — Kolam renang, koneksi Wi-Fi, area parkir, lift, lobi, *gym*, dan fasilitas penunjang.
6. **`lokasi`** — Kemudahan akses jalan, lokasi strategis (dekat mal/pusat kota), dan kondisi lalu lintas sekitar.
7. **`harga`** — Kesesuaian tarif menginap dengan fasilitas dan kualitas layanan (*value for money*).

Setiap aspek dievaluasi ke dalam **4 kelas sentimen**:

- **`positif`** — Tamu memberikan pujian atau menyatakan kepuasan pada aspek tersebut.
- **`netral`** — Tamu memberikan penilaian standar/biasa saja atau opini campuran yang seimbang.
- **`negatif`** — Tamu menyampaikan keluhan atau ketidakpuasan pada aspek tersebut.
- **`none`** — Aspek tersebut tidak disebutkan sama sekali di dalam ulasan.

---

## Cara Menjalankan Dashboard Secara Lokal

1. **Clone repositori ini:**
   ```bash
   git clone https://github.com/Hiroyuuki01/Project_ML.git
   cd Project_ML
   ```

2. **Buat dan aktifkan *virtual environment* (opsional namun disarankan):**
   ```bash
   # Windows (PowerShell)
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1

   # Linux / macOS
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Instal seluruh dependensi:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Jalankan aplikasi dashboard Streamlit:**
   ```bash
   streamlit run app.py
   ```
   Dashboard akan otomatis terbuka di peramban pada alamat `http://localhost:8501`.
