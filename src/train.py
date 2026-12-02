"""EDA + modelagem + avaliacao financeira + serializacao.  Uso: python -m src.train"""
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report, f1_score,
                             recall_score, roc_auc_score, confusion_matrix)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split

from src.data_prep import DROP, TARGET, build_pipeline, clean, load_raw
from src.features import add_comprometimento_renda

warnings.filterwarnings("ignore")
SEED = 42
CUSTO_FP = 1.0   # bom pagador recusado: juros que o banco deixa de ganhar (unidade)
CUSTO_FN = 5.0   # mau pagador aprovado: perda de principal (~5x o juro perdido)
OUT = "reports"


def eda(df_raw):
    r = {}
    print("Dimensoes:", df_raw.shape)
    print(df_raw.dtypes)
    desc = df_raw.describe().T
    print(desc)
    desc.to_csv(f"{OUT}/describe.csv")
    r["nulos"] = df_raw.isna().sum()[lambda s: s > 0].to_dict()
    r["duplicados"] = int(df_raw.duplicated().sum())
    r["balanceamento"] = df_raw[TARGET].value_counts(normalize=True).round(4).to_dict()

    d = add_comprometimento_renda(df_raw)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    sns.countplot(x=TARGET, data=df_raw, ax=ax[0]); ax[0].set_title("Desbalanceamento do alvo (loan_status)")
    sns.boxplot(x=TARGET, y="comprometimento_renda", data=d, ax=ax[1]); ax[1].set_yscale("log")
    ax[1].set_title("Comprometimento de renda (%) por classe (log)")
    sns.histplot(df_raw["person_income"], bins=60, ax=ax[2]); ax[2].set_xscale("log")
    ax[2].set_title("Distribuicao da renda (log)")
    plt.tight_layout(); plt.savefig(f"{OUT}/eda_graficos.png", dpi=110); plt.close()

    plt.figure(figsize=(9, 7))
    sns.heatmap(d.select_dtypes("number").corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Matriz de correlacao"); plt.tight_layout(); plt.savefig(f"{OUT}/eda_correlacao.png", dpi=110); plt.close()

    plt.figure(figsize=(8, 4))
    sns.barplot(x="loan_grade", y=TARGET, data=df_raw.sort_values("loan_grade"), estimator=np.mean)
    plt.title("Taxa de inadimplencia por loan_grade"); plt.tight_layout()
    plt.savefig(f"{OUT}/eda_grade.png", dpi=110); plt.close()
    r["inadimplencia_por_grade"] = df_raw.groupby("loan_grade")[TARGET].mean().round(3).to_dict()
    return r


def metricas(pipe, X, y):
    p = pipe.predict_proba(X)[:, 1]
    yh = (p >= 0.5).astype(int)
    return {"f1": f1_score(y, yh), "recall": recall_score(y, yh), "roc_auc": roc_auc_score(y, p)}


def custo(y, yhat):
    tn, fp, fn, tp = confusion_matrix(y, yhat).ravel()
    return fp * CUSTO_FP + fn * CUSTO_FN, int(fp), int(fn)


def main():
    raw = load_raw()
    res = {"eda": eda(raw)}
    df, rel = clean(raw)
    res["limpeza"] = rel
    print(rel)

    X = df.drop(columns=[TARGET] + DROP)
    y = df[TARGET]
    # split ANTES de qualquer imputacao/escala/transformacao estatistica
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    familias = {
        "LogisticRegression": ("C", [0.001, 0.01, 0.1, 10],
                               lambda v: LogisticRegression(C=v, class_weight="balanced", max_iter=2000)),
        "RandomForest": ("max_depth", [2, 5, 10, 25],
                         lambda v: RandomForestClassifier(max_depth=v, n_estimators=200, class_weight="balanced",
                                                          n_jobs=-1, random_state=SEED)),
    }
    linhas, treinados = [], {}
    for fam, (hp, vals, mk) in familias.items():
        for v in vals:
            pipe = build_pipeline(mk(v))
            cv_auc = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="roc_auc", n_jobs=1).mean()
            pipe.fit(Xtr, ytr)
            mt, me = metricas(pipe, Xtr, ytr), metricas(pipe, Xte, yte)
            linhas.append({"familia": fam, "hiperparametro": f"{hp}={v}", "cv_auc_treino": cv_auc,
                           "treino_f1": mt["f1"], "teste_f1": me["f1"],
                           "treino_recall": mt["recall"], "teste_recall": me["recall"],
                           "treino_auc": mt["roc_auc"], "teste_auc": me["roc_auc"],
                           "gap_auc": mt["roc_auc"] - me["roc_auc"]})
            treinados[(fam, v)] = pipe
            print(linhas[-1])
    tab = pd.DataFrame(linhas).round(4)
    tab.to_csv(f"{OUT}/tabela_overfitting.csv", index=False)
    res["tabela"] = tab.to_dict("records")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, fam in zip(ax, familias):
        t = tab[tab.familia == fam]
        a.plot(t.hiperparametro, t.treino_auc, "o-", label="Treino"); a.plot(t.hiperparametro, t.teste_auc, "s-", label="Teste")
        a.set_title(f"{fam}: ROC-AUC treino vs teste"); a.legend(); a.set_ylim(0.7, 1.01)
    plt.tight_layout(); plt.savefig(f"{OUT}/overfitting.png", dpi=110); plt.close()

    # melhor de cada familia pelo CV no TREINO (teste fica so para avaliacao final)
    campeoes = {}
    for fam, (hp, vals, _) in familias.items():
        # maior AUC em CV entre as configs sem overfitting relevante (gap treino-teste < 0.03)
        t = tab[tab.familia == fam].reset_index(drop=True)
        ok = t[t.gap_auc < 0.03]
        i = int(ok.cv_auc_treino.idxmax()); campeoes[fam] = (fam, vals[i])
    res["escolhidos_por_cv"] = {k: str(v[1]) for k, v in campeoes.items()}

    fin = {}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for a, (fam, key) in zip(ax, campeoes.items()):
        pipe = treinados[key]
        # threshold escolhido com probabilidades OOF do treino (sem olhar o teste)
        oof = cross_val_predict(build_pipeline(pipe.named_steps["clf"]), Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
        ths = np.arange(0.05, 0.96, 0.01)
        custos = [custo(ytr, (oof >= t).astype(int))[0] for t in ths]
        th = float(ths[int(np.argmin(custos))])
        p = pipe.predict_proba(Xte)[:, 1]
        c05, fp05, fn05 = custo(yte, (p >= 0.5).astype(int))
        cth, fpth, fnth = custo(yte, (p >= th).astype(int))
        print(f"\n=== {fam} {key[1]} threshold={th:.2f} ===")
        rep = classification_report(yte, (p >= th).astype(int), target_names=["adimplente(0)", "inadimplente(1)"])
        print(rep)
        ConfusionMatrixDisplay.from_predictions(yte, (p >= th).astype(int), ax=a, colorbar=False)
        a.set_title(f"{fam} (thr={th:.2f})")
        fin[fam] = {"param": key[1], "threshold": th, "custo_thr05": c05, "fp_05": fp05, "fn_05": fn05,
                    "custo_thr_otimo": cth, "fp": fpth, "fn": fnth, "roc_auc_teste": roc_auc_score(yte, p),
                    "report": rep}
    plt.tight_layout(); plt.savefig(f"{OUT}/matrizes_confusao.png", dpi=110); plt.close()
    res["financeiro"] = fin

    venc = min(fin, key=lambda f: fin[f]["custo_thr_otimo"])
    res["campeao"] = venc
    pipe = treinados[campeoes[venc]]
    joblib.dump({"pipeline": pipe, "threshold": fin[venc]["threshold"], "modelo": venc,
                 "custo_fp": CUSTO_FP, "custo_fn": CUSTO_FN}, "models/credit_model.joblib")
    json.dump(res, open(f"{OUT}/resultados.json", "w"), indent=2, default=str)
    print("\nCAMPEAO:", venc, fin[venc]["threshold"])


if __name__ == "__main__":
    main()

