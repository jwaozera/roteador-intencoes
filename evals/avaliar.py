"""Avaliação comparativa no conjunto de teste: local, só LLM e roteador híbrido."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit


def amostrar_teste_estratificado(
    df_teste: pd.DataFrame,
    tamanho_amostra: int = 600,
    semente: int = 42,
) -> pd.DataFrame:
    """Extrai amostra estratificada do conjunto de teste preservando a proporção das intenções."""
    if tamanho_amostra >= len(df_teste):
        return df_teste.reset_index(drop=True)

    contagens = df_teste["intencao"].value_counts()
    classes_raras = contagens[contagens < 2].index.tolist()

    if classes_raras:
        df_raras = df_teste.loc[df_teste["intencao"].isin(classes_raras)]
        df_comuns = df_teste.loc[~df_teste["intencao"].isin(classes_raras)].reset_index(drop=True)
        restante = max(1, tamanho_amostra - len(df_raras))
        splitter = StratifiedShuffleSplit(
            n_splits=1,
            train_size=min(restante, len(df_comuns) - 1),
            random_state=semente,
        )
        indices, _ = next(splitter.split(df_comuns, df_comuns["intencao"]))
        amostra = pd.concat([df_raras, df_comuns.iloc[indices]], ignore_index=True)
        return amostra.sample(frac=1.0, random_state=semente).reset_index(drop=True)

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=tamanho_amostra,
        random_state=semente,
    )
    indices, _ = next(splitter.split(df_teste, df_teste["intencao"]))
    return df_teste.iloc[indices].reset_index(drop=True)
