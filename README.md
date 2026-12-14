# Food System Resilience Prediction: DSC RASIO 10.0

**Finalis Data Science Competition RASIO 10.0 | Solusi Babak Penyisihan Tim SAYA MASIH SANGGUP | Skor Penyisihan 91.0837**

[![DSC RASIO 10.0](https://img.shields.io/badge/DSC%20RASIO-10.0-0b6e4f)](https://www.kaggle.com/competitions/food-system-resilience-prediction-dsc-rasio-2026)
[![Finalis](https://img.shields.io/badge/Hasil-Finalis-c9a227)](#hasil-babak-penyisihan)
[![Babak Penyisihan](https://img.shields.io/badge/Babak%20Penyisihan-Skor%2091.0837-6a1b9a)](#hasil-babak-penyisihan)
[![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20beff?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/food-system-resilience-prediction-dsc-rasio-2026)
[![PyTorch](https://img.shields.io/badge/PyTorch-GCN-ee4c2c?logo=pytorch&logoColor=white)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

> [!IMPORTANT]
> Repo ini adalah solusi **babak penyisihan Data Science Competition (DSC) RASIO 10.0**. Pada babak ini tim **SAYA MASIH SANGGUP (No. Peserta 026DSC2026)** meraih **skor penyisihan 91.0837** dan lolos sebagai **Finalis DSC RASIO 10.0**.

Repo ini memuat notebook, slide presentasi Final Round, dan dokumentasi solusi kami untuk Food System Resilience Prediction, kasus Data Science Competition RASIO 10.0 dalam rangkaian Padjadjaran Statistics Olympiad 10.0 (HIMASTA Universitas Padjadjaran). Tugasnya adalah memprediksi Food System Resilience Index tahun 2026 untuk 358 region di 11 negara Asia Tenggara, dinilai dengan RMSE. Solusi kami menggabungkan model tabular, Graph Convolutional Network spasial, dan BGNN dalam satu ensemble, lalu menyempurnakannya dengan lapisan koreksi residual.

*English summary is available [below](#english-summary).*

## Daftar isi

- [Hasil babak penyisihan](#hasil-babak-penyisihan)
- [Tim](#tim)
- [Tentang lomba](#tentang-lomba)
- [Ringkasan solusi](#ringkasan-solusi)
- [Temuan dari data](#temuan-dari-data)
- [Isi repo](#isi-repo)
- [Cara menjalankan](#cara-menjalankan)
- [English summary](#english-summary)
- [Lisensi dan sitasi](#lisensi-dan-sitasi)

## Hasil babak penyisihan

| | |
|---|---|
| Lomba | Data Science Competition RASIO 10.0 (DSC RASIO 10.0) |
| Kasus | Food System Resilience Prediction (prediksi Indeks Ketahanan Sistem Pangan 2026) |
| Penyelenggara | Padjadjaran Statistics Olympiad 10.0, HIMASTA Universitas Padjadjaran |
| Babak | Penyisihan, daring di Kaggle Competition (September 2026) |
| Tim | SAYA MASIH SANGGUP (No. Peserta 026DSC2026) |
| Skor penyisihan | 91.0837 |
| **Hasil** | **Finalis, lolos ke Final Round** |

Sebagai finalis, tim kami mempresentasikan analisis babak penyisihan di hadapan dewan juri pada Final Round, 10 Oktober 2026. Slide presentasinya ada di folder [presentation/](presentation/) dan bisa dibuka online lewat [Canva](https://canva.link/on2cweb0yfintxh).

## Tim

| Nama | Peran |
|---|---|
| Havid Jibril Pamenan | Ketua tim ([GitHub](https://github.com/havidjibril-dev), [LinkedIn](https://www.linkedin.com/in/havidjibril), [Kaggle](https://www.kaggle.com/havidjibril), [ORCID](https://orcid.org/0009-0004-3033-8368)) |
| Nasya Putri Raudhah Dahlan | Anggota tim |

## Tentang lomba

**Tugas.** Memprediksi `food_system_resilience_index` setiap region untuk tahun 2026 dari data historis 2010-2025. Target berada di rentang 0 sampai 100.

**Data.** Panel 358 region di 11 negara Asia Tenggara (Indonesia, Malaysia, Singapura, Thailand, Vietnam, Filipina, Brunei, Kamboja, Laos, Myanmar, dan Timor-Leste), berisi label tahunan, metadata region (negara dan zona iklim), 49 indikator tahunan, serta graf tetangga antar-region dengan 1.743 sisi.

**Metrik.** Root Mean Squared Error (RMSE) pada data uji tersembunyi.

**Aturan penting.** Seluruh fitur dibangun dari data resmi panitia, model dilatih dari nol, dan notebook harus dapat direproduksi persis sama dengan submisi yang dipilih. Solusi kami memenuhi semua ketentuan tersebut.

## Ringkasan solusi

```mermaid
flowchart TD
    A["Label FSI, metadata region,<br/>graf tetangga 1.743 sisi"] --> B["Panel region x tahun<br/>358 region, 2010-2026"]
    B --> C["14 fitur dari informasi tahun sebelumnya<br/>temporal, statistik expanding,<br/>kelompok negara dan iklim, tetangga graf"]
    C --> D["9 model dasar dengan validasi walk-forward 2018-2025<br/>Linear, HGB, ExtraTrees, CatBoost, k-NN,<br/>SpatialGCN 1 lapis, 2 lapis, 2 lapis + tetangga, BGNN"]
    D --> E["Blend berbobot<br/>optimasi SLSQP + penyusutan 30%"]
    E --> F["Koreksi residual<br/>ExtraTrees dengan 42 meta-fitur,<br/>dipilih lewat nested walk-forward"]
    F --> G["Prediksi akhir = blend + 20% x koreksi"]
```

### 1. Rekayasa fitur

Empat belas fitur dibangun dari riwayat target yang sudah digeser satu tahun, sehingga setiap baris dibangun dari informasi sampai tahun sebelumnya.

| Kelompok | Fitur | Isi |
|---|---|---|
| Temporal | `lag1` sampai `lag4`, `ewma1` | nilai region pada empat tahun terakhir dan rata-rata bergerak eksponensial |
| Statistik riwayat | `exp_std`, `exp_min`, `exp_max` | statistik expanding sampai tahun t-1 |
| Hierarki | `eb_mean`, `country_year_mean`, `climatezone_year_mean` | rata-rata region dengan penyusutan Empirical Bayes, rata-rata negara, dan rata-rata zona iklim |
| Spasial | `nb_ewma`, `nb2hop_ewma` | rata-rata berbobot tetangga 1-hop dan 2-hop pada graf region |
| Tren | `trend_slope5` | arah perubahan lima tahun terakhir |

### 2. Sembilan model dasar

| Keluarga | Model | Bobot blend |
|---|---|---|
| Klasik | ExtraTrees (residual terhadap `nb_ewma`) | 0,377 |
| Spasial | SpatialGCN 2 lapis + fitur tetangga (`gcn2nb`) | 0,227 |
| Klasik | k-NN | 0,090 |
| Spasial | SpatialGCN 2 lapis (`gcn2layer`) | 0,074 |
| Boosting + GNN | BGNN (Boost-then-Convolve) | 0,069 |
| Klasik | CatBoost (residual terhadap `eb_mean`) | 0,063 |
| Klasik | Regresi linear | 0,033 |
| Spasial | SpatialGCN 1 lapis (`gcn1layer`) | 0,033 |
| Klasik | HistGradientBoosting (residual terhadap `eb_mean`) | 0,033 |

Model pohon dilatih pada residual terhadap level region, sehingga fokus mempelajari deviasi tahunan. Model pohon dirata-ratakan dari 10 seed dengan bobot sampel yang meluruh 0,8 per tahun. SpatialGCN memperlakukan 358 region sebagai simpul graf, sehingga informasi region tetangga ikut mengalir ke prediksi. Lapis kedua menjangkau tetangga dua langkah dan memberi hasil terbaik saat dipadukan dengan fitur tetangga. BGNN melatih ExtraTrees dan GCN secara bergantian selama enam putaran, sehingga pola tabular dan spasial tertangkap bersamaan.

### 3. Blend dan koreksi residual

Bobot blend dicari dengan optimasi SLSQP dari 31 titik awal, lalu disusutkan 30% ke bobot seragam agar stabil. Ensemble sembilan model ini mengungguli setiap model tunggalnya, karena model klasik, spasial, dan hibrida saling melengkapi.

Lapisan berikutnya menyempurnakan blend dengan mempelajari pola residualnya. ExtraTrees dilatih pada residual out-of-fold dengan 42 meta-fitur dalam enam kelompok: prediksi blend, nilai tahun sebelumnya, informasi spasial, selisih prediksi, ketidaksepakatan antar-model, dan dinamika temporal. Besaran koreksi dipilih lewat nested walk-forward dari 24 kandidat, dan pemenangnya adalah penyusutan 20%: prediksi akhir = prediksi blend + 20% x koreksi.

### 4. Validasi bebas kebocoran

Validasi memakai walk-forward dengan expanding window: setiap tahun 2018 sampai 2025 diprediksi dari model yang dilatih pada seluruh tahun sebelumnya. Lapisan koreksi divalidasi dengan nested walk-forward, sehingga model koreksi belajar dari residual masa lalu. Rata-rata Empirical Bayes juga dihitung ulang di setiap lipatan.

## Temuan dari data

1. **Level region adalah fondasi prediksi.** Perbedaan antar-region menjelaskan 62,7% variasi Food System Resilience Index, sekitar 1,7 kali variasi dari tahun ke tahun di dalam region. Karena itu fitur hierarki (`eb_mean`, rata-rata negara dan zona iklim) dan pelatihan pada residual terhadap level region menjadi inti pipeline.
2. **Persistensi tahunan yang kuat.** Autokorelasi lag 1 sebesar 0,711 lalu menurun bertahap ke 0,597 pada lag 4, sehingga tahun terakhir membawa sinyal terkuat. Inilah dasar fitur lag dan EWMA.
3. **Region yang bertetangga punya kondisi serupa.** Graf tetangga memberi sinyal tambahan yang paling efektif ditangkap SpatialGCN 2 lapis yang dipadukan dengan fitur tetangga, model dengan bobot terbesar kedua di blend.
4. **Ensemble mengungguli model tunggal.** Setiap model memberi kontribusi berarti saat digabung, karena keunggulan model klasik, spasial, dan hibrida saling melengkapi.
5. **Perbedaan antarnegara terlihat jelas di prediksi 2026.** Separuh region di tengah distribusi berada di kisaran indeks 40 sampai 56, dan rata-rata per negara terentang dari sekitar 39 (Indonesia) sampai 59 (Laos).

## Isi repo

```
food-system-resilience-prediction-dsc-rasio-10/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md                                    cara menaruh data kompetisi
├── notebooks/
│   └── 026DSC2026_SAYAMASIHSANGGUP_Notebook.ipynb   notebook submisi, lengkap dengan output run Kaggle
└── presentation/
    └── 026DSC2026_Presentation_File.pdf             slide presentasi Final Round
```

Notebook adalah versi yang dikumpulkan ke panitia. Sel kode dan output-nya sama persis dengan run Kaggle, dan sel markdown penjelasan ditambahkan di antaranya agar alurnya mudah diikuti.

Data kompetisi adalah milik panitia dan bisa diunduh dari [halaman Kaggle kompetisi](https://www.kaggle.com/competitions/food-system-resilience-prediction-dsc-rasio-2026/data) setelah bergabung dengan kompetisi.

## Cara menjalankan

### Di Kaggle

1. Buka `notebooks/026DSC2026_SAYAMASIHSANGGUP_Notebook.ipynb` di Kaggle (File, Import Notebook).
2. Tambahkan data kompetisi lewat Add Input (Food System Resilience Prediction DSC RASIO 2026).
3. Pilih accelerator **GPU T4 x2**.
4. Jalankan **Run All**. Sel terakhir menulis `submission.csv` ke `/kaggle/working/`.

### Di komputer sendiri

```bash
git clone https://github.com/havidjibril-dev/food-system-resilience-prediction-dsc-rasio-10.git
cd food-system-resilience-prediction-dsc-rasio-10
pip install -r requirements.txt
```

Letakkan data sesuai [data/README.md](data/README.md), lalu arahkan `DATA_DIR` di sel kode pertama serta path `sample_submission.csv` dan `submission.csv` di sel kode terakhir ke folder data dan folder kerja kamu.

## English summary

This repository contains the **preliminary round** solution of team **SAYA MASIH SANGGUP** (participant ID 026DSC2026) for **Food System Resilience Prediction**, the case of the **Data Science Competition (DSC) RASIO 10.0** at Padjadjaran Statistics Olympiad 10.0 (HIMASTA Universitas Padjadjaran). **With a preliminary score of 91.0837, our team advanced as a Finalist** and presented the analysis to the judges in the Final Round.

The task is to predict the 2026 Food System Resilience Index of 358 regions across 11 Southeast Asian countries from 2010-2025 history, evaluated with RMSE. Our pipeline builds 14 leakage-free features (lags, expanding statistics, Empirical Bayes region means, country and climate-zone means, and 1-hop and 2-hop neighbour aggregates on the region graph) and trains nine base models with expanding-window walk-forward validation: linear regression, HistGradientBoosting, ExtraTrees, CatBoost, k-NN, three SpatialGCN variants and a BGNN (boost-then-convolve). Tree models learn residuals around the region level. The models are blended with SLSQP-optimised weights shrunk 30% toward uniform, and a final ExtraTrees residual-correction layer on 42 meta-features, selected through nested walk-forward validation, adds 20% of its correction to the blend.

## Lisensi dan sitasi

Kode dirilis dengan [Lisensi MIT](LICENSE). Data kompetisi adalah milik panitia DSC RASIO 10.0.

Kalau repo ini membantu pekerjaanmu, kamu bisa mengutipnya lewat tombol "Cite this repository" di GitHub (berkas [CITATION.cff](CITATION.cff)).

---

**Kata kunci:** DSC RASIO 10.0, Data Science Competition RASIO 10.0, RASIO 10.0, Food System Resilience Prediction, Food System Resilience Index, Padjadjaran Statistics Olympiad 10.0, HIMASTA UNPAD, Universitas Padjadjaran, Kaggle, prediksi ketahanan pangan, ketahanan sistem pangan, Asia Tenggara, spatio-temporal forecasting, panel data, Graph Convolutional Network, GCN, BGNN, ensemble, residual correction, walk-forward validation, Empirical Bayes.
