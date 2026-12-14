# Data kompetisi

Data Food System Resilience Prediction DSC RASIO 10.0 adalah milik panitia dan bisa diunduh dari halaman Kaggle kompetisi setelah bergabung dengan kompetisi:

https://www.kaggle.com/competitions/food-system-resilience-prediction-dsc-rasio-2026/data

Struktur yang dipakai notebook:

```
data/
├── train_labels.csv
├── sample_submission.csv
└── predictor_variables/
    ├── region_metadata.csv
    ├── neighbor_graph.csv
    └── ...                  indikator tahunan lainnya
```

Di Kaggle, notebook membaca data dari `/kaggle/input/competitions/food-system-resilience-prediction-DSC-RASIO-2026`. Untuk menjalankan di komputer sendiri, arahkan `DATA_DIR` di sel kode pertama ke folder ini.
