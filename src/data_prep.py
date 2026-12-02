"""Carga, limpeza e pipeline de pre-processamento."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import NOVA_FEATURE, add_comprometimento_renda

TARGET = "loan_status"
# loan_percent_income e quase a mesma informacao da nova feature (redundante).
DROP = ["loan_percent_income"]
CATEGORICAS = ["person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file"]
NUMERICAS = ["person_age", "person_income", "person_emp_length", "loan_amnt",
             "loan_int_rate", "cb_person_cred_hist_length", NOVA_FEATURE]


def load_raw(path="data/opcao_A.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame):
    """Remove duplicados e registros com valores fisicamente impossiveis.

    Retorna (df_limpo, relatorio). Idade > 100 e tempo de emprego > 60 anos sao
    erros de digitacao (nao outliers legitimos), entao a linha e removida.
    Renda e valor do emprestimo ficam: sao assimetricos, mas legitimos; sao
    tratados com log1p no pipeline.
    """
    rel = {"linhas_iniciais": len(df)}
    df = df.drop_duplicates().reset_index(drop=True)
    rel["duplicados_removidos"] = rel["linhas_iniciais"] - len(df)
    n = len(df)
    df = df[(df["person_age"] <= 100) & (df["person_emp_length"].fillna(0) <= 60)]
    rel["impossiveis_removidos"] = n - len(df)
    rel["linhas_finais"] = len(df)
    return df.reset_index(drop=True), rel


def build_preprocessor() -> ColumnTransformer:
    num = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
    ])
    cat = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([("num", num, NUMERICAS), ("cat", cat, CATEGORICAS)])


def build_pipeline(clf) -> Pipeline:
    return Pipeline([
        ("features", FunctionTransformer(add_comprometimento_renda, validate=False)),
        ("prep", build_preprocessor()),
        ("clf", clf),
    ])
