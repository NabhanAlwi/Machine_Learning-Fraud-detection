"""Muat data, one-hot, log1p, split stratified 70/15/15, standardisasi."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

KATEGORI = ["merchant_category", "channel"]


def siapkan_data(path, seed=42):
    df = pd.read_csv(path)
    y = df["is_fraud"].to_numpy(dtype=float)
    X = df.drop(columns=["transaction_id", "is_fraud"])
    X["amount_idr"] = np.log1p(X["amount_idr"])
    X = pd.get_dummies(X, columns=KATEGORI, dtype=float)

    idx = np.arange(len(df))
    latih, sisa = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    val, uji = train_test_split(sisa, test_size=0.50, stratify=y[sisa], random_state=seed)

    # fit HANYA di data latih (mencegah data leakage)
    scaler = StandardScaler().fit(X.iloc[latih])
    data = {
        nama: (scaler.transform(X.iloc[i]), y[i])
        for nama, i in (("latih", latih), ("val", val), ("uji", uji))
    }
    return data, df.iloc[uji].reset_index(drop=True)
