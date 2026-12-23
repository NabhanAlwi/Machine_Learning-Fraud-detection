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
_Draf berdasarkan run dengan parameter contoh (16-8, ReLU, η=0,01, β=0,9). Setelah config.json diganti, cocokkan ulang semua angka dan kesimpulan, lalu tulis dengan bahasa sendiri._

**Pengaruh momentum.** Dengan β=0,9, loss validasi terbaik tercapai di epoch 14; tanpa momentum di epoch 28. Pada bentuk v ← βv + g, gradien yang searah terakumulasi sehingga langkah efektif mendekati η/(1−β), yaitu sekitar 10 kali η. Jadi percepatan ini sebagian besar berasal dari langkah yang lebih besar. Kualitas akhirnya hampir sama: F1 0,613 (momentum) vs 0,631 (tanpa), PR-AUC 0,694 vs 0,692. Selisih F1 hanya berasal dari 1 true positive dan 2 false positive pada 78 kasus fraud di data uji, dengan satu seed. Itu belum cukup untuk menyatakan salah satu lebih baik.

**Arsitektur dan aktivasi.** Dua hidden layer (16, 8) mampu memodelkan interaksi antarfitur, misalnya nominal tidak wajar yang terjadi bersamaan dengan perangkat baru. ReLU memiliki turunan 1 untuk z positif sehingga gradien tidak banyak menyusut seperti pada sigmoid (turunan maksimum 0,25); inisialisasi He menjaga skala sinyalnya. Risikonya adalah neuron "mati" bila z selalu negatif. Eksperimen ini tidak membandingkan arsitektur atau aktivasi lain, sehingga tidak ada klaim bahwa konfigurasi ini yang terbaik.

**Kesalahan model.** Model momentum melewatkan 32 dari 78 fraud (daftar: hasil/false_negative.csv). Fraud yang lolos cenderung tampak biasa: rata-rata amount_to_avg_ratio 2,73 (fraud tertangkap 8,58; sah 1,24) dan jarak 6,8 km (tertangkap 22,4; sah 22,7). Contoh: TX007577, Rp357.300, jam 12, groceries online, 4,8 km, rasio 1,73, probabilitas hanya 0,013. Dari fitur yang tersedia, transaksi ini hampir tidak bisa dibedakan dari belanja biasa; kartu yang baru berumur 41 hari tidak cukup sebagai sinyal.

**Keterbatasan.** Class weight membuat keluaran sigmoid bukan probabilitas yang terkalibrasi, karena itu ambang terpilih tinggi (sekitar 0,94). Ambang dipilih dari sekitar 78 fraud validasi sehingga bisa berubah cukup besar antar seed. Fitur hour diperlakukan linear, padahal jam 23 dan jam 0 berdekatan; encoding sin/cos layak dicoba.
