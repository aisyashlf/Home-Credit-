# 🏦 Home Credit Default Risk Prediction

Memprediksi kemungkinan nasabah mengalami gagal bayar, agar pemberi pinjaman dapat menilai risiko dengan lebih baik tanpa menutup akses bagi nasabah yang layak.

**Tools:** Python · pandas · NumPy · Matplotlib · Seaborn · scikit-learn · LightGBM · XGBoost · Optuna · Google Colab

## 📌 Latar Belakang

Banyak orang kesulitan memperoleh pinjaman karena riwayat kreditnya minim atau tidak ada. Proyek ini memanfaatkan data pengajuan pinjaman dan riwayat transaksi dari dataset [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) untuk membangun model klasifikasi biner (`TARGET = 1` berarti mengalami kesulitan bayar).

**Tantangan utama:**
- **Volume data besar:** sekitar **58,5 juta baris** data mentah dalam 8 tabel relasional.
- Kelas sangat tidak seimbang: hanya **8,07%** dari 307.511 nasabah yang gagal bayar.

## 🗂️ Skala Data

| File | Isi | Jumlah baris |
|---|---|---:|
| `application_train.csv` | Pengajuan pinjaman (berlabel) | 307.511 |
| `application_test.csv` | Pengajuan pinjaman (tanpa label) | 48.744 |
| `previous_application.csv` | Pengajuan sebelumnya | 1.670.214 |
| `credit_card_balance.csv` | Saldo bulanan kartu kredit | 3.840.312 |
| `bureau.csv` | Riwayat kredit di biro kredit | 1.716.428 |
| `bureau_balance.csv` | Status bulanan kredit di biro | 27.299.925 |
| `POS_CASH_balance.csv` | Saldo bulanan POS dan pinjaman tunai | 10.001.358 |
| `installments_payments.csv` | Riwayat pembayaran cicilan | 13.605.401 |
| **Total** | **8 tabel** | **58.489.893** |

## 🔄 Alur Pengerjaan

| Tahap | Yang dikerjakan | Notebook |
|---|---|---|
| 1. Data Cleaning | Penanganan missing value, data negatif, dan outlier (winsorisasi IQR), feature engineering, count encoding | [Cleaning](./%5BCleaning_Data%5D_Home_Credit_Scorecard_Model.ipynb) |
| 2. Agregasi | Meringkas tabel riwayat per nasabah (mean, max, min, sum, var) lalu menggabungkannya | [Agregasi](./%5BAgregasi%5D_Home_Credit_Scorecard_Model.ipynb) |
| 3. Modeling & EDA | LightGBM dan XGBoost, tuning dengan Optuna, evaluasi, dan eksplorasi data | [ML & EDA](./%5BML_%26_EDA%5D_Home_Credit_Scorecard_Model_ipynb.ipynb) |

**Contoh fitur baru:** `CREDIT_TO_INCOME`, `ANNUITY_TO_INCOME`, `GOODS_TO_CREDIT`, `INCOME_PER_PERSON`, `PAYMENT_RATE`.

## 📊 Hasil Model

Evaluasi pada data validasi (20%, stratified split), threshold 0,5:

| Model | ROC-AUC | Recall (gagal bayar) | Precision (gagal bayar) | Accuracy |
|---|---|---|---|---|
| LightGBM | 0,781 | 63,7% | 19,9% | 76,4% |
| **XGBoost** | **0,782** | **67,4%** | 19,0% | 74,1% |

- Performa kedua model hampir setara, dengan XGBoost sedikit lebih tinggi pada AUC.
- XGBoost menangkap sekitar 2 dari 3 nasabah gagal bayar, tetapi banyak nasabah lancar ikut ditandai berisiko. Threshold perlu disesuaikan dengan biaya bisnis.

## 💡 Insight Utama

- **Skor eksternal** (`EXT_SOURCE_2` dan `EXT_SOURCE_3`) adalah fitur terpenting pada kedua model.
- **Riwayat pembayaran dan pengajuan sebelumnya** ikut masuk dalam 15 fitur teratas.
- **Pendidikan:** tingkat gagal bayar *lower secondary* (±11%) lebih tinggi dibanding *higher education* (±5%).
- **Gender:** tingkat gagal bayar laki-laki (±10%) lebih tinggi daripada perempuan (±7%).
- **Jenis penghasilan:** *maternity leave* dan *unemployed* tampak paling berisiko, namun jumlah sampelnya sangat kecil sehingga belum bisa digeneralisasi.

## ▶️ Cara Menjalankan

1. Unduh dataset dari Kaggle dan simpan di Google Drive pada folder `Home Credit/`.
2. Jalankan notebook di Google Colab secara berurutan: **Cleaning → Agregasi → ML & EDA**.
3. Sesuaikan path file bila perlu, dan pindahkan file hasil tiap tahap ke folder yang dibaca tahap berikutnya.
4. Gunakan runtime GPU untuk training.

## 🚀 Pengembangan Selanjutnya

- Cross-validation agar estimasi performa lebih stabil.
- Menyamakan proses preprocessing dan encoding antara data train dan test.
- Optimasi threshold dan interpretasi model dengan SHAP.
- Membangun scorecard kredit dari probabilitas model.
