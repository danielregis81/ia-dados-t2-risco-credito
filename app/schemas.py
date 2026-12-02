"""Contrato Pydantic da API."""
from typing import Literal

from pydantic import BaseModel, Field


class Cliente(BaseModel):
    person_age: int = Field(..., ge=18, le=100)
    person_income: float = Field(..., gt=0)
    person_home_ownership: Literal["RENT", "OWN", "MORTGAGE", "OTHER"]
    person_emp_length: float | None = Field(None, ge=0, le=60)
    loan_intent: Literal["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    loan_amnt: float = Field(..., gt=0)
    loan_int_rate: float | None = Field(None, ge=0, le=100)
    cb_person_default_on_file: Literal["Y", "N"]
    cb_person_cred_hist_length: int = Field(..., ge=0, le=80)


class Predicao(BaseModel):
    probabilidade_inadimplencia: float
    threshold: float
    classificacao_risco: Literal["ALTO", "BAIXO"]
    acao_recomendada: str
