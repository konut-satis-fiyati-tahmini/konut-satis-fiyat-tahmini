import json
import sys
from pathlib import Path
from functools import lru_cache

import joblib
import pandas as pd

KOK = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(KOK / "kaynak"))

import konut_model  # noqa: E402,F401  (kaydedilen model bu modüldeki fonksiyonları kullanır)

MODEL_YOLU = KOK / "modeller" / "nihai_model.pkl"

VARSAYILAN_YOLU = (
    KOK / "arayuz" / "arayuz_varsayilanlar.json"
)

FT2_M2 = 0.092903


@lru_cache(maxsize=1)
def model_yukle():
    return joblib.load(MODEL_YOLU)


@lru_cache(maxsize=1)
def varsayilanlar_yukle():
    with open(VARSAYILAN_YOLU, encoding="utf-8") as f:
        return json.load(f)


def ev_satiri_olustur(tipik, girdi):

    ev = dict(tipik)

    ev.update({
        "Neighborhood": girdi["mahalle"],
        "OverallQual": girdi["kalite"],
        "OverallCond": girdi["durum"],
        "ExterQual": girdi["dis_kalite"],
        "KitchenQual": girdi["mutfak"],
        "YearBuilt": girdi["yapim"],
        "YearRemodAdd": max(
            girdi["yenileme"], girdi["yapim"]
        ),
        "YrSold": girdi["satis_yili"],
        "1stFlrSF": girdi["kat1"],
        "2ndFlrSF": girdi["kat2"],
        "GrLivArea": (
            girdi["kat1"]
            + girdi["kat2"]
            + ev.get("LowQualFinSF", 0)
        ),
        "FullBath": girdi["tam_banyo"],
        "HalfBath": girdi["yarim_banyo"],
        "GarageCars": girdi["garaj"],
        "Fireplaces": girdi["somine"],
    })

    # Bodrum kontrolü
    bodrum = girdi["bodrum"]

    if bodrum == 0:
        ev.update({
            "TotalBsmtSF": 0,
            "BsmtFinSF1": 0,
            "BsmtFinSF2": 0,
            "BsmtUnfSF": 0,
            "BsmtFullBath": 0,
            "BsmtHalfBath": 0
        })

        for s in [
            "BsmtQual", "BsmtCond",
            "BsmtExposure", "BsmtFinType1",
            "BsmtFinType2"
        ]:
            ev[s] = "None"

    else:
        oran = bodrum / tipik["TotalBsmtSF"]

        ev["TotalBsmtSF"] = bodrum

        for s in [
            "BsmtFinSF1",
            "BsmtFinSF2",
            "BsmtUnfSF"
        ]:
            ev[s] = tipik[s] * oran

    # Garaj kontrolü
    if girdi["garaj"] == 0:

        ev["GarageArea"] = 0

        for s in [
            "GarageType", "GarageFinish",
            "GarageQual", "GarageCond"
        ]:
            ev[s] = "None"

    # Şömine kontrolü
    if girdi["somine"] == 0:
        ev["FireplaceQu"] = "None"

    elif ev["FireplaceQu"] == "None":
        ev["FireplaceQu"] = "TA"

    return pd.DataFrame([ev])


def fiyat_tahmin_et(girdi):

    model = model_yukle()
    ayar = varsayilanlar_yukle()

    tipik = ayar["tipik_ev"]

    ev = ev_satiri_olustur(tipik, girdi)

    fiyat = float(model.predict(ev)[0])

    mae = ayar["test_mae"]
    p90 = ayar["test_p90"]

    yasam_m2 = (
        girdi["kat1"] + girdi["kat2"]
    ) * FT2_M2

    return {
        "tahmini_fiyat": round(fiyat, 2),
        "alt_sinir": round(max(fiyat - p90, 0), 2),
        "ust_sinir": round(fiyat + p90, 2),
        "yasam_alani_m2": round(yasam_m2, 2),
        "metrekare_fiyati": round(
            fiyat / yasam_m2, 2
        ),
        "para_birimi": "USD",
        "model": ayar["model_adi"],
        "r2": ayar["test_r2"],
        "mae": mae,
        "p90": p90
    }
