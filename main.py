"""Jalankan seluruh eksperimen: python main.py"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve,
                             precision_score, recall_score)

from gradcheck import gradient_check
from nn import MLP
from preprocess import siapkan_data

DIR = Path(__file__).resolve().parent
HASIL = DIR / "hasil"


def latih(cfg, data, beta):
    Xtr, ytr = data["latih"]
    Xva, yva = data["val"]
    # class weight "balanced": N / (2 * jumlah data kelas itu), dari data latih
    w_pos = len(ytr) / (2 * ytr.sum())
    w_neg = len(ytr) / (2 * (len(ytr) - ytr.sum()))
    wtr = np.where(ytr == 1, w_pos, w_neg)
    wva = np.where(yva == 1, w_pos, w_neg)

    model = MLP(Xtr.shape[1], cfg["hidden_layers"], cfg["activation"], cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])   # urutan batch sama untuk semua beta
    riwayat = {"latih": [], "val": []}
    terbaik, bobot_terbaik, epoch_terbaik, sabar = np.inf, None, 0, 0

    for epoch in range(1, cfg["max_epochs"] + 1):
        urutan = rng.permutation(len(ytr))
        for s in range(0, len(ytr), cfg["batch_size"]):
            i = urutan[s:s + cfg["batch_size"]]
            gW, gb = model.backward(Xtr[i], ytr[i], wtr[i])
            model.step(gW, gb, cfg["learning_rate"], beta)

        riwayat["latih"].append(model.loss(Xtr, ytr, wtr))
        riwayat["val"].append(model.loss(Xva, yva, wva))
        if riwayat["val"][-1] < terbaik - 1e-5:
            terbaik, epoch_terbaik, sabar = riwayat["val"][-1], epoch, 0
            bobot_terbaik = model.salin_bobot()
        else:
            sabar += 1
            if sabar >= cfg["patience"]:
                break

    if bobot_terbaik is None:
        raise RuntimeError("Loss tidak valid (NaN). Periksa learning rate.")
    model.muat_bobot(bobot_terbaik)
    return model, riwayat, epoch_terbaik


def pilih_ambang(y, p):
    """Ambang dengan F1 tertinggi di data VALIDASI."""
    precision, recall, ambang = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(ambang[np.argmax(f1[:-1])])


def evaluasi(model, data):
    Xva, yva = data["val"]
    Xte, yte = data["uji"]
    ambang = pilih_ambang(yva, model.predict_proba(Xva))
    p = model.predict_proba(Xte)
    pred = (p >= ambang).astype(int)
    return {
        "ambang": ambang,
        "confusion_matrix_[[TN,FP],[FN,TP]]": confusion_matrix(yte, pred).tolist(),
        "precision": precision_score(yte, pred, zero_division=0),
        "recall": recall_score(yte, pred),
        "f1": f1_score(yte, pred),
        "pr_auc": average_precision_score(yte, p),
    }, p, pred


def main():
    cfg = json.loads((DIR / "config.json").read_text(encoding="utf-8"))
    HASIL.mkdir(exist_ok=True)
    if cfg["parameter_masih_contoh"]:
        print("PERINGATAN: parameter masih CONTOH. Isi config.json sesuai lembar NIM Anda.")

    cek = {a: gradient_check(a) for a in ("sigmoid", "tanh", "relu")}
    print("Gradient check:", cek)
    if max(cek.values()) >= 1e-5:
        raise SystemExit("Gradient check GAGAL")

    data, df_uji = siapkan_data(DIR / "transaksi_fraud.csv", cfg["seed"])
    nama = {"momentum": cfg["momentum"], "tanpa_momentum": 0.0}
    semua = {"config": cfg, "gradient_check": cek, "model": {}}
    plt.figure(figsize=(9, 5))

    for i, (kunci, beta) in enumerate(nama.items()):
        model, riwayat, ep = latih(cfg, data, beta)
        metrik, p, pred = evaluasi(model, data)
        metrik.update(beta=beta, epoch_terbaik=ep, epoch_dijalankan=len(riwayat["val"]))
        semua["model"][kunci] = metrik
        x = range(1, len(riwayat["val"]) + 1)
        plt.plot(x, riwayat["latih"], f"C{i}-", label=f"latih, beta={beta}")
        plt.plot(x, riwayat["val"], f"C{i}--", label=f"validasi, beta={beta}")
        if kunci == "momentum":
            fn = df_uji.assign(prob_fraud=p.round(4))[(df_uji.is_fraud == 1) & (pred == 0)]
            fn.to_csv(HASIL / "false_negative.csv", index=False)

    plt.xlabel("Epoch")
    plt.ylabel("BCE berbobot")
    plt.title("Loss latih dan validasi")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(HASIL / "loss.png", dpi=150)
    (HASIL / "metrik.json").write_text(json.dumps(semua, indent=2), encoding="utf-8")
    tulis_readme(cfg, semua)
    print(json.dumps(semua["model"], indent=2))


def tulis_readme(cfg, semua):
    """Perbarui hanya blok otomatis di README.md."""
    baris = []
    if cfg["parameter_masih_contoh"]:
        baris.append("> **PERINGATAN: angka di bawah memakai parameter CONTOH.**\n")
    baris += [
        f"NIM: {cfg['nim']}  \nNama: {cfg['nama']}\n",
        f"Hidden {cfg['hidden_layers']}, aktivasi {cfg['activation']}, "
        f"η = {cfg['learning_rate']}, β = {cfg['momentum']}\n",
        "| Model | β | Epoch terbaik / jalan | Ambang | Precision | Recall | F1 | PR-AUC | TN / FP / FN / TP |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for k, m in semua["model"].items():
        cm = m["confusion_matrix_[[TN,FP],[FN,TP]]"]
        baris.append(
            f"| {k} | {m['beta']} | {m['epoch_terbaik']} / {m['epoch_dijalankan']} "
            f"| {m['ambang']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} "
            f"| {m['f1']:.4f} | {m['pr_auc']:.4f} "
            f"| {cm[0][0]} / {cm[0][1]} / {cm[1][0]} / {cm[1][1]} |")
    baris.append("\nSelisih relatif gradient check: " + ", ".join(
        f"{a} = {v:.1e}" for a, v in semua["gradient_check"].items()))
    blok = "<!-- AUTO -->\n" + "\n".join(baris) + "\n<!-- /AUTO -->"
    path = DIR / "README.md"
    teks = path.read_text(encoding="utf-8")
    path.write_text(re.sub(r"<!-- AUTO -->.*<!-- /AUTO -->", lambda _: blok,
                           teks, flags=re.S), encoding="utf-8")


if __name__ == "__main__":
    main()
