"""Feature engineering reutilizada no treino e na API."""
import numpy as np
import pandas as pd

NOVA_FEATURE = "comprometimento_renda"


def add_comprometimento_renda(df: pd.DataFrame) -> pd.DataFrame:
    """comprometimento_renda = (loan_amnt / person_income) * 100.

    Renda nula ou negativa vira NaN (evita divisao por zero); o imputador
    do pipeline trata o NaN depois, ajustado so no treino.
    """
    out = df.copy()
    renda = out["person_income"].astype(float).where(out["person_income"] > 0)
    out[NOVA_FEATURE] = (out["loan_amnt"].astype(float) / renda) * 100
    out[NOVA_FEATURE] = out[NOVA_FEATURE].replace([np.inf, -np.inf], np.nan)
    return out
