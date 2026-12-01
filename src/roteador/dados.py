"""Carregamento e divisão em partições do dataset MASSIVE (pt-PT)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

PARTICOES_VALIDAS = ("train", "dev", "test")
ROTULO_FORA_DO_ESCOPO = "fora_do_escopo"

# 6 intenções removidas do treino e remapeadas para fora_do_escopo em dev/test
INTENCOES_FORA_DO_ESCOPO: tuple[str, ...] = (
    "cooking_recipe",
    "iot_coffee",
    "play_game",
    "qa_currency",
    "qa_stock",
    "transport_ticket",
)


@dataclass(frozen=True)
class ConjuntoDados:
    """Partições de treino, validação (dev) e teste."""

    treino: pd.DataFrame
    dev: pd.DataFrame
    teste: pd.DataFrame


def carregar_massive(caminho: Path | str) -> pd.DataFrame:
    """Lê o arquivo JSONL do MASSIVE e retorna DataFrame padronizado."""
    caminho_arquivo = Path(caminho)
    if not caminho_arquivo.exists():
        raise FileNotFoundError(
            f"Arquivo de dados não encontrado em '{caminho_arquivo}'. "
            "Execute 'python scripts/baixar_dados.py' primeiro."
        )

    registros: list[dict[str, str]] = []
    with caminho_arquivo.open("r", encoding="utf-8") as arquivo:
        for linha in arquivo:
            linha = linha.strip()
            if not linha:
                continue
            item = json.loads(linha)
            registros.append(
                {
                    "id": str(item["id"]),
                    "texto": str(item["utt"]),
                    "intencao": str(item["intent"]),
                    "cenario": str(item.get("scenario", "")),
                    "particao": str(item["partition"]),
                }
            )

    df = pd.DataFrame(registros)
    if df.empty:
        raise ValueError(f"Nenhum registro válido encontrado em '{caminho_arquivo}'.")
    return df


def separar_particoes(df: pd.DataFrame) -> ConjuntoDados:
    """Divide o DataFrame completo nas partições train, dev e test."""
    colunas = ["id", "texto", "intencao", "cenario", "particao"]
    treino = df.loc[df["particao"] == "train", colunas].reset_index(drop=True)
    dev = df.loc[df["particao"] == "dev", colunas].reset_index(drop=True)
    teste = df.loc[df["particao"] == "test", colunas].reset_index(drop=True)
    return ConjuntoDados(treino=treino, dev=dev, teste=teste)


def aplicar_fora_do_escopo(
    dados: ConjuntoDados,
    intencoes_excluidas: tuple[str, ...] = INTENCOES_FORA_DO_ESCOPO,
) -> ConjuntoDados:
    """Remove intenções escolhidas do treino e as rotula como fora_do_escopo em dev/test."""
    excluidas = set(intencoes_excluidas)

    treino = dados.treino.loc[~dados.treino["intencao"].isin(excluidas)].reset_index(drop=True)

    dev = dados.dev.copy()
    dev["intencao_original"] = dev["intencao"]
    dev.loc[dev["intencao"].isin(excluidas), "intencao"] = ROTULO_FORA_DO_ESCOPO

    teste = dados.teste.copy()
    teste["intencao_original"] = teste["intencao"]
    teste.loc[teste["intencao"].isin(excluidas), "intencao"] = ROTULO_FORA_DO_ESCOPO

    return ConjuntoDados(treino=treino, dev=dev, teste=teste)


def carregar_conjunto_dados(
    caminho: Path | str,
    intencoes_excluidas: tuple[str, ...] = INTENCOES_FORA_DO_ESCOPO,
) -> ConjuntoDados:
    """Atalho para carregar o JSONL, dividir partições e aplicar fora_do_escopo."""
    df = carregar_massive(caminho)
    particoes = separar_particoes(df)
    return aplicar_fora_do_escopo(particoes, intencoes_excluidas=intencoes_excluidas)


def extrair_exemplos_por_intencao(df_treino: pd.DataFrame) -> dict[str, str]:
    """Seleciona um exemplo representativo (o primeiro ordenado por id) para cada intenção."""
    ordenado = df_treino.sort_values("id", kind="stable")
    primeiros = ordenado.drop_duplicates(subset=["intencao"], keep="first")
    return dict(zip(primeiros["intencao"], primeiros["texto"], strict=True))
