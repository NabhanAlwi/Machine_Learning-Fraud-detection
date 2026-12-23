# Tugas P10B: Fraud Detection dengan MLP dari Nol

## Cara menjalankan
```bash
pip install -r requirements.txt && python main.py
```
Letakkan `transaksi_fraud.csv` sefolder dengan `main.py`. Konfigurasi ada di `config.json`.

## Konfigurasi dan hasil
<!-- AUTO -->
> **PERINGATAN: angka di bawah memakai parameter CONTOH.**

NIM: 251552010012  
Nama: NABHAN_ALWI_AR-RIFQI

Hidden [16, 8], aktivasi relu, η = 0.01, β = 0.9

| Model | β | Epoch terbaik / jalan | Ambang | Precision | Recall | F1 | PR-AUC | TN / FP / FN / TP |
|---|---|---|---|---|---|---|---|---|
| momentum | 0.9 | 14 / 24 | 0.9418 | 0.6389 | 0.5897 | 0.6133 | 0.6941 | 1396 / 26 / 32 / 46 |
| tanpa_momentum | 0.0 | 28 / 38 | 0.9244 | 0.6620 | 0.6026 | 0.6309 | 0.6916 | 1398 / 24 / 31 / 47 |

Selisih relatif gradient check: sigmoid = 1.8e-11, tanh = 2.4e-11, relu = 1.6e-11
<!-- /AUTO -->

![Kurva loss](hasil/loss.png)

## Metode
- `transaction_id` dibuang, `amount_idr` di-log(1+x), kategori di-one-hot.
- Split stratified 70/15/15, seed 42. Scaler di-fit hanya pada data latih.
- Data tidak seimbang: **class weight** pada loss. Dipilih dibanding oversampling karena tidak menduplikasi data dan waktu per epoch tidak bertambah.
- Ambang dipilih dari F1 tertinggi di validasi. Data uji hanya untuk evaluasi akhir.

## Analisis

## Analisis

**Momentum.** Dengan momentum 0,9, loss validasi paling rendah didapat di epoch 14. Tanpa momentum baru di epoch 28. Kemungkinan besar ini karena gradien yang arahnya sama terus menumpuk, jadi langkah update-nya lebih besar (bisa mendekati 10 kali learning rate). Tapi hasil akhirnya mirip: F1 0,613 dengan momentum dan 0,631 tanpa momentum, sedangkan PR-AUC 0,694 dan 0,692. Bedanya cuma 1 true positive dan 2 false positive, dan saya hanya mencoba satu seed. Jadi di percobaan ini momentum membuat training lebih cepat, tetapi belum terbukti membuat model lebih akurat.

**Arsitektur dan aktivasi.** Saya memakai dua hidden layer (16 dan 8 neuron) dengan ReLU dan inisialisasi He. Secara teori, ReLU membuat gradien tidak cepat mengecil seperti pada sigmoid, karena turunannya 1 untuk input positif. Kekurangannya, neuron bisa "mati" kalau inputnya selalu negatif. Saya tidak membandingkan dengan arsitektur atau aktivasi lain, jadi saya tidak bisa bilang ini konfigurasi terbaik.

**Kesalahan model.** Dari 78 fraud di data uji, 32 lolos. Fraud yang lolos umumnya terlihat seperti transaksi biasa. Rata-rata amount_to_avg_ratio-nya 2,73, jauh di bawah fraud yang tertangkap (8,58). Jaraknya juga dekat, rata-rata 6,8 km. Contohnya TX007577: Rp357.300, jam 12 siang, belanja groceries online, 4,8 km dari rumah. Model hanya memberi probabilitas 0,013. Umur kartunya memang baru 41 hari, tetapi itu tidak cukup bagi model untuk curiga.

**Keterbatasan.** Karena memakai class weight, output model tidak bisa dibaca langsung sebagai peluang fraud, dan ambang terbaiknya jadi tinggi (sekitar 0,94). Ambang itu juga dipilih dari data validasi yang fraud-nya sedikit, jadi bisa berubah kalau seed diganti. Selain itu, jam masih dianggap angka biasa, padahal jam 23 dan jam 0 sebenarnya berdekatan.