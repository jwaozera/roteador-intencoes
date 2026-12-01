"""Classificador local de intenções (TF-IDF + Regressão Logística com calibração Platt)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


def criar_pipeline_base(max_iter: int = 1000, c_reg: float = 4.0) -> Pipeline:
    """Cria o pipeline TF-IDF (n-gramas de caracteres + palavras) com Regressão Logística."""
    extrator = FeatureUnion(
        transformer_list=[
            (
                "char_wb",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    modelo = LogisticRegression(
        C=c_reg,
        max_iter=max_iter,
        random_state=42,
    )
    return Pipeline(
        steps=[
            ("extrator", extrator),
            ("modelo", modelo),
        ]
    )


def criar_classificador(
    calibrar: bool = True,
    cv_calibracao: int = 3,
    max_iter: int = 1000,
    c_reg: float = 4.0,
) -> Pipeline | CalibratedClassifierCV:
    """Retorna o classificador base ou calibrado com Platt scaling (method='sigmoid')."""
    base = criar_pipeline_base(max_iter=max_iter, c_reg=c_reg)
    if not calibrar:
        return base
    return CalibratedClassifierCV(
        estimator=base,
        method="sigmoid",
        cv=cv_calibracao,
    )


def treinar_classificador(
    textos: Sequence[str],
    rotulos: Sequence[str],
    calibrar: bool = True,
    cv_calibracao: int = 3,
) -> Any:
    """Treina e retorna o classificador local sobre textos e rótulos fornecidos."""
    estimador = criar_classificador(calibrar=calibrar, cv_calibracao=cv_calibracao)
    estimador.fit(list(textos), list(rotulos))
    return estimador


def salvar_classificador(modelo: Any, caminho: Path | str) -> Path:
    """Persiste o modelo treinado em disco via joblib."""
    destino = Path(caminho)
    destino.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, destino)
    return destino


def carregar_classificador(caminho: Path | str) -> Any:
    """Carrega o modelo salvo via joblib."""
    origem = Path(caminho)
    if not origem.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado em '{origem}'. Execute 'python scripts/treinar.py' primeiro."
        )
    return joblib.load(origem)
