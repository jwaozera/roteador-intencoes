"""Avaliação comparativa no conjunto de teste: local, só LLM e roteador híbrido."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit

from roteador.classificador import prever_com_confianca
from roteador.dados import ROTULO_FORA_DO_ESCOPO
from roteador.llm import ClassificadorLLM, ErroClassificacaoLLM
from roteador.roteador import RoteadorIntencoes


@dataclass(frozen=True)
class MetricasEstrategia:
    """Resumo quantitativo de uma estratégia sobre a amostra de teste."""

    estrategia: str
    acuracia: float
    f1_macro: float
    recall_fora_escopo: float
    pct_chamadas_llm: float
    tokens_totais: int
    latencia_p50_ms: float
    latencia_p95_ms: float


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


def _calcular_metricas(
    nome: str,
    y_true: list[str],
    y_pred: list[str],
    rotas_llm: int,
    tokens_totais: int,
    latencias_ms: list[float],
) -> MetricasEstrategia:
    total = len(y_true)
    acuracia = float(accuracy_score(y_true, y_pred))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    mascara_fora = y_true_arr == ROTULO_FORA_DO_ESCOPO
    recall_fora = (
        float(np.mean(y_pred_arr[mascara_fora] == ROTULO_FORA_DO_ESCOPO))
        if np.any(mascara_fora)
        else 0.0
    )

    p50 = float(np.percentile(latencias_ms, 50)) if latencias_ms else 0.0
    p95 = float(np.percentile(latencias_ms, 95)) if latencias_ms else 0.0

    return MetricasEstrategia(
        estrategia=nome,
        acuracia=acuracia,
        f1_macro=f1_macro,
        recall_fora_escopo=recall_fora,
        pct_chamadas_llm=rotas_llm / total if total else 0.0,
        tokens_totais=tokens_totais,
        latencia_p50_ms=p50,
        latencia_p95_ms=p95,
    )


def avaliar_somente_local(modelo: object, df_amostra: pd.DataFrame) -> MetricasEstrategia:
    """Avalia o classificador local isolado (0 chamadas ao LLM)."""
    textos = df_amostra["texto"].tolist()
    y_true = df_amostra["intencao"].tolist()
    y_pred: list[str] = []
    latencias: list[float] = []

    for texto in textos:
        inicio = time.perf_counter()
        pred = prever_com_confianca(modelo, texto)
        latencias.append((time.perf_counter() - inicio) * 1000.0)
        y_pred.append(pred.intencao)

    return _calcular_metricas("Somente local (Platt)", y_true, y_pred, 0, 0, latencias)


def avaliar_somente_llm(
    cliente_llm: ClassificadorLLM,
    df_amostra: pd.DataFrame,
    pausa_segundos: float = 0.0,
) -> MetricasEstrategia:
    """Avalia 100% das mensagens enviadas ao LLM."""
    textos = df_amostra["texto"].tolist()
    y_true = df_amostra["intencao"].tolist()
    y_pred: list[str] = []
    latencias: list[float] = []
    tokens = 0
    chamadas_llm = 0

    for texto in textos:
        inicio = time.perf_counter()
        try:
            res = cliente_llm.classificar(texto)
            latencia = res.latencia_ms if res.latencia_ms > 0 else (
                (time.perf_counter() - inicio) * 1000.0
            )
            y_pred.append(res.intencao)
            tokens += res.tokens_total
            chamadas_llm += 1
            if pausa_segundos > 0 and not res.cache_hit:
                time.sleep(pausa_segundos)
        except ErroClassificacaoLLM:
            latencia = (time.perf_counter() - inicio) * 1000.0
            y_pred.append(ROTULO_FORA_DO_ESCOPO)
        latencias.append(latencia)

    return _calcular_metricas(
        "Somente LLM (Gemini)",
        y_true,
        y_pred,
        chamadas_llm,
        tokens,
        latencias,
    )


def avaliar_hibrido(
    roteador: RoteadorIntencoes,
    df_amostra: pd.DataFrame,
    pausa_segundos: float = 0.0,
) -> MetricasEstrategia:
    """Avalia o roteador híbrido usando o limiar calibrado."""
    textos = df_amostra["texto"].tolist()
    y_true = df_amostra["intencao"].tolist()
    y_pred: list[str] = []
    latencias: list[float] = []
    tokens = 0
    chamadas_llm = 0

    for texto in textos:
        res = roteador.classificar(texto)
        y_pred.append(res.intencao)
        latencias.append(res.latencia_ms)
        tokens += res.tokens
        if res.rota == "llm":
            chamadas_llm += 1
            if pausa_segundos > 0:
                time.sleep(pausa_segundos)

    nome = f"Híbrido (limiar={roteador.limiar_confianca:.2f})"
    return _calcular_metricas(nome, y_true, y_pred, chamadas_llm, tokens, latencias)
