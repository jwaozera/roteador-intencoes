"""Carregamento e divisão em partições do dataset MASSIVE (pt-PT)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

PARTICOES_VALIDAS = ("train", "dev", "test")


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
