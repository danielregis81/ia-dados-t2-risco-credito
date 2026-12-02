"""API FastAPI.  Rodar: uvicorn app.main:app --reload"""
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI

from app.schemas import Cliente, Predicao

ART = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ART.update(joblib.load("models/credit_model.joblib"))
    yield


app = FastAPI(title="Risco de Credito", version="1.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "modelo": ART.get("modelo"), "threshold": ART.get("threshold")}


@app.post("/predict", response_model=Predicao)
def predict(c: Cliente):
    df = pd.DataFrame([c.model_dump()])
    p = float(ART["pipeline"].predict_proba(df)[0, 1])
    alto = p >= ART["threshold"]
    return Predicao(
        probabilidade_inadimplencia=round(p, 4),
        threshold=round(ART["threshold"], 4),
        classificacao_risco="ALTO" if alto else "BAIXO",
        acao_recomendada="Negar ou reanalisar o credito (risco de inadimplencia)" if alto
        else "Aprovar o credito",
    )
