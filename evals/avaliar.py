"""Avaliação comparativa no conjunto de teste: local, só LLM e roteador híbrido."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit

from roteador.classificador import carregar_classificador, prever_com_confianca
from roteador.config import obter_configuracoes
from roteador.dados import (
    ROTULO_FORA_DO_ESCOPO,
    carregar_conjunto_dados,
    extrair_exemplos_por_intencao,
)
from roteador.llm import ClassificadorLLM, ClienteGemini, ErroClassificacaoLLM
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


def formatar_tabela_markdown(
    resultados: list[MetricasEstrategia],
    tamanho_amostra: int,
    n_fora_escopo: int,
    limiar: float,
    incluir_pendentes_llm: bool = False,
) -> str:
    """Formata a lista de métricas como tabela Markdown pronta para o README."""
    linhas = [
        "# Resultados no conjunto de teste",
        "",
        f"- **Amostra estratificada:** {tamanho_amostra} mensagens (semente fixa `42`)",
        f"- **Casos `fora_do_escopo` na amostra:** {n_fora_escopo} "
        f"({n_fora_escopo / tamanho_amostra:.1%})",
        f"- **Limiar escolhido no dev:** `{limiar:.2f}`",
        "",
        "| Estratégia | Acurácia | F1-macro | Recall `fora_do_escopo` | "
        "% chamadas LLM | Tokens totais | Latência p50 (ms) | Latência p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in resultados:
        linhas.append(
            f"| {item.estrategia} | {item.acuracia:.2%} | {item.f1_macro:.2%} | "
            f"{item.recall_fora_escopo:.2%} | {item.pct_chamadas_llm:.1%} | "
            f"{item.tokens_totais:,} | {item.latencia_p50_ms:.2f} | {item.latencia_p95_ms:.2f} |"
        )

    if incluir_pendentes_llm:
        linhas.append(
            "| Somente LLM (Gemini) | *pendente* | *pendente* | *pendente* | "
            "100.0% | *pendente* | *pendente* | *pendente* |"
        )
        linhas.append(
            f"| Híbrido (limiar={limiar:.2f}) | *pendente* | *pendente* | *pendente* | "
            "*pendente* | *pendente* | *pendente* | *pendente* |"
        )
        linhas.extend(
            [
                "",
                "> Defina `GEMINI_API_KEY` no `.env` e execute `python evals/avaliar.py` "
                "para preencher as linhas de LLM e Híbrido com cache em disco.",
            ]
        )

    return "\n".join(linhas) + "\n"


def main() -> None:
    cfg = obter_configuracoes()
    parser = argparse.ArgumentParser(description="Avalia local, LLM e híbrido no test.")
    parser.add_argument("--dados", type=Path, default=cfg.caminho_dados)
    parser.add_argument("--modelo", type=Path, default=cfg.caminho_modelo)
    parser.add_argument("--limiar", type=float, default=cfg.limiar_confianca)
    parser.add_argument("--amostra", type=int, default=600)
    parser.add_argument("--semente", type=int, default=42)
    parser.add_argument("--pausa-segundos", type=float, default=0.5)
    parser.add_argument(
        "--somente-local",
        action="store_true",
        help="Executa apenas o baseline local (não exige GEMINI_API_KEY).",
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=Path("evals/resultados/tabela.md"),
    )
    args = parser.parse_args()

    dados = carregar_conjunto_dados(args.dados)
    df_amostra = amostrar_teste_estratificado(
        dados.teste,
        tamanho_amostra=args.amostra,
        semente=args.semente,
    )
    n_fora = int((df_amostra["intencao"] == ROTULO_FORA_DO_ESCOPO).sum())

    modelo = carregar_classificador(args.modelo)
    resultados = [avaliar_somente_local(modelo, df_amostra)]
    pendentes_llm = args.somente_local or not cfg.gemini_api_key

    if not pendentes_llm:
        exemplos = extrair_exemplos_por_intencao(dados.treino)
        cliente_llm = ClienteGemini(
            api_key=cfg.gemini_api_key,
            intencoes_validas=[str(c) for c in modelo.classes_],
            modelo=cfg.modelo_llm,
            exemplos_por_intencao=exemplos,
            timeout_segundos=cfg.llm_timeout_segundos,
            caminho_cache=cfg.caminho_cache_llm,
        )
        resultados.append(
            avaliar_somente_llm(cliente_llm, df_amostra, pausa_segundos=args.pausa_segundos)
        )
        roteador = RoteadorIntencoes(
            modelo_local=modelo,
            limiar_confianca=args.limiar,
            cliente_llm=cliente_llm,
        )
        resultados.append(
            avaliar_hibrido(roteador, df_amostra, pausa_segundos=args.pausa_segundos)
        )

    markdown = formatar_tabela_markdown(
        resultados=resultados,
        tamanho_amostra=len(df_amostra),
        n_fora_escopo=n_fora,
        limiar=args.limiar,
        incluir_pendentes_llm=pendentes_llm,
    )
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    args.saida.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"Tabela salva em: {args.saida.resolve()}")


if __name__ == "__main__":
    main()
