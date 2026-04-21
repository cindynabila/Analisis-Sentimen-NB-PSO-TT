# Analisis Sentimen Ulasan TikTok Shop di Google Play Store

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-NLP-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Google Colab](https://img.shields.io/badge/Open_in-Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)](https://colab.research.google.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

> **Author:** Cindy Nabila Putri  
> **Dataset:** 1.000 ulasan TikTok Shop dari Google Play Store (Juni 2024)

---

## Ringkasan Hasil

| Model | Akurasi | F1-Score |
|---|---|---|
| Naive Bayes Tanpa SMOTE | 81.10% | 80.58% |
| Naive Bayes + SMOTE | 84.76% | 84.42% |
| **Naive Bayes + PSO** | **86.59%** | — |

**PSO meningkatkan akurasi +5.49%** dibanding Naive Bayes standar.

---

## Deskripsi

Penelitian ini menganalisis sentimen ulasan pengguna aplikasi **TikTok Shop** yang diambil dari **Google Play Store**. Ulasan diklasifikasikan ke dalam 2 kelas sentimen:

- **Positif** (skor 4–5 bintang): ulasan puas dan memuji aplikasi
- **Negatif** (skor 1–3 bintang): ulasan keluhan dan kritik

Tiga model dibandingkan untuk menemukan yang terbaik:
1. **Naive Bayes standar** — baseline
2. **Naive Bayes + SMOTE** — mengatasi ketidakseimbangan kelas
3. **Naive Bayes + PSO** — optimasi parameter `alpha` dan `fit_prior` menggunakan Particle Swarm Optimization

---

## Dataset

| Atribut | Detail |
|---|---|
| Sumber | Google Play Store — TikTok Shop |
| Jumlah data awal | 1.000 ulasan |
| Jumlah setelah preprocessing | 816 ulasan |
| Distribusi sentimen | 487 Negatif (59.7%) / 329 Positif (40.3%) |
| Periode scraping | Juni 2024 |

**Kolom data:**

| Kolom | Keterangan |
|---|---|
| `userName` | Nama pengguna |
| `score` | Rating bintang (1–5) |
| `at` | Tanggal ulasan |
| `content` | Isi ulasan |

---

## Metodologi

### Pipeline NLP

```
Data Mentah (CSV)
       ↓
Cleaning (hapus URL, mention, karakter khusus)
       ↓
Case Folding (lowercase)
       ↓
Filter panjang (4–50 kata)
       ↓
Normalisasi (kata gaul → baku)
       ↓
Stopword Removal (PySastrawi)
       ↓
Tokenisasi
       ↓
Stemming (PySastrawi)
       ↓
Labeling (score ≤3 = negative, score >3 = positif)
       ↓
TF-IDF Vectorization
       ↓
SMOTE (penyeimbangan kelas)
       ↓
Naive Bayes + Optimasi PSO
       ↓
Evaluasi: Akurasi, F1-Score, Confusion Matrix
```

### PSO untuk Optimasi Parameter Naive Bayes

PSO mengoptimasi 2 parameter:
- **alpha** (Laplace smoothing) — rentang [0.1, 10]
- **fit_prior** (pakai prior probabilitas kelas) — boolean

```python
# Fungsi fitness PSO
def fitness_function(x):
    nb = MultinomialNB(alpha=abs(x[0]), fit_prior=bool(round(abs(x[1]))))
    nb.fit(X_train, y_train)
    return -accuracy_score(y_test, nb.predict(X_test))
```

---

## Temuan Utama

### Kata Paling Sering Muncul

| Kata | Frekuensi |
|---|---|
| jual | 252 |
| tiktok | 210 |
| aplikasi | 184 |
| produk | 177 |
| seller | 133 |
| akun | 130 |
| langgar | 124 |
| mudah | 110 |
| bantu | 108 |
| cair | 87 |

### Insight Sentimen
- **Keluhan terbanyak:** pencairan dana lama, akun dinonaktifkan, poin pelanggaran, verifikasi gagal
- **Pujian terbanyak:** kemudahan jualan, membantu UMKM, fitur yang lengkap, proses cepat

---

## Struktur Repository

```
tiktok-sentiment-analysis/
│
├── Sentiment_Analysis_TikTokShop.ipynb  ← Notebook utama
├── scrapped_data.csv                     ← Dataset ulasan
├── requirements.txt
└── README.md
```

---

## Cara Menjalankan

### Google Colab (Rekomendasi)
1. Buka [Google Colab](https://colab.research.google.com/)
2. Upload file `Sentiment_Analysis_TikTokShop.ipynb`
3. Upload file `scrapped_data.csv`
4. Jalankan cell dari atas ke bawah

> ⚠️ Proses stemming memakan waktu ±3–5 menit karena menggunakan PySastrawi

### Lokal
```bash
git clone https://github.com/USERNAME/tiktok-sentiment-analysis.git
cd tiktok-sentiment-analysis
pip install -r requirements.txt
jupyter notebook Sentiment_Analysis_TikTokShop.ipynb
```

---

## Requirements

```
pandas>=1.3
numpy>=1.21
scikit-learn>=1.0
nltk>=3.6
PySastrawi>=1.2
matplotlib>=3.4
seaborn>=0.11
wordcloud>=1.8
imbalanced-learn>=0.10
pyswarm>=0.6
jupyter>=1.0
```

---

## Kontak

**Cindy Nabila Putri**  
S1 Statistika — Universitas Muhammadiyah Semarang  
📧 cindynabilaputri605@gmail.com  
🔗 [LinkedIn](https://www.linkedin.com/in/cindy-nabila-putri-193022181/)
