from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from api.prediction import (
    fiyat_tahmin_et,
    model_yukle,
    varsayilanlar_yukle
)


@asynccontextmanager
async def lifespan(app: FastAPI):

    model_yukle()
    varsayilanlar_yukle()

    print("Konut tahmin modeli yuklendi.")

    yield


app = FastAPI(
    title="Konut Fiyatlandirici API",
    description=(
        "Makine ogrenmesi ile konut "
        "satis fiyati tahmin servisi"
    ),
    version="1.0.0",
    lifespan=lifespan
)


Kalite = Literal["Ex", "Gd", "TA", "Fa", "Po"]


class KonutGirdi(BaseModel):

    mahalle: str = "NAmes"

    kalite: int = Field(default=6, ge=1, le=10)

    durum: int = Field(default=5, ge=1, le=10)

    dis_kalite: Kalite = "TA"

    mutfak: Kalite = "TA"

    kat1: int = Field(default=1086, ge=1, le=5000)

    kat2: int = Field(default=0, ge=0, le=3000)

    bodrum: int = Field(default=990, ge=0, le=4000)

    yapim: int = Field(default=1972, ge=1872, le=2010)

    yenileme: int = Field(default=1993, ge=1872, le=2010)

    satis_yili: int = Field(default=2010, ge=2006, le=2010)

    tam_banyo: int = Field(default=2, ge=0, le=4)

    yarim_banyo: int = Field(default=0, ge=0, le=3)

    garaj: int = Field(default=2, ge=0, le=4)

    somine: int = Field(default=1, ge=0, le=3)

    @model_validator(mode="after")
    def girdileri_kontrol_et(self):

        mahalleler = varsayilanlar_yukle()["mahalleler"]

        if self.mahalle not in mahalleler:
            raise ValueError("Gecersiz mahalle kodu.")

        if self.yapim > self.satis_yili:
            raise ValueError(
                "Yapim yili satis yilindan buyuk olamaz."
            )

        if self.yenileme < self.yapim:
            raise ValueError(
                "Yenileme yili yapim yilindan kucuk olamaz."
            )

        if self.yenileme > self.satis_yili:
            raise ValueError(
                "Yenileme yili satis yilindan buyuk olamaz."
            )

        return self


@app.get("/")
def ana_sayfa():

    return {
        "proje": "Konut Satis Fiyati Tahmini",
        "surum": "1.0.0",
        "durum": "Aktif",
        "dokumantasyon": "/docs"
    }


@app.get("/health")
def saglik_kontrolu():

    model_yukle()

    return {
        "status": "healthy",
        "model_loaded": True
    }


@app.get("/model-info")
def model_bilgileri():

    ayar = varsayilanlar_yukle()

    return {
        "model": ayar["model_adi"],
        "test_r2": ayar["test_r2"],
        "test_mae": ayar["test_mae"],
        "test_p90": ayar["test_p90"],
        "egitim_konut_sayisi": 1164,
        "test_konut_sayisi": 292,
        "girdi_sayisi": 15,
        "para_birimi": "USD"
    }


@app.post("/predict")
def tahmin(girdi: KonutGirdi):

    try:
        return fiyat_tahmin_et(girdi.model_dump())

    except Exception as hata:

        print(f"Tahmin hatasi: {hata}")

        raise HTTPException(
            status_code=500,
            detail="Model tahmini sirasinda hata olustu."
        )
