"""Testes para carga de dados e separação de intenções fora do escopo."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from roteador.dados import (
    INTENCOES_FORA_DO_ESCOPO,
    ROTULO_FORA_DO_ESCOPO,
    carregar_conjunto_dados,
    carregar_massive,
    extrair_exemplos_por_intencao,
)


def _criar_jsonl_sintetico(caminho: Path) -> Path:
    linhas = [
        {
            "id": "1",
            "utt": "acorda-me às 7",
            "intent": "alarm_set",
            "scenario": "alarm",
            "partition": "train",
        },
        {
            "id": "2",
            "utt": "como fazer bolo",
            "intent": "cooking_recipe",
            "scenario": "cooking",
            "partition": "train",
        },
        {
            "id": "3",
            "utt": "qual o tempo hoje",
            "intent": "weather_query",
            "scenario": "weather",
            "partition": "train",
        },
        {
            "id": "4",
            "utt": "toca música",
            "intent": "play_music",
            "scenario": "play",
            "partition": "dev",
        },
        {
            "id": "5",
            "utt": "faz um café",
            "intent": "iot_coffee",
            "scenario": "iot",
            "partition": "dev",
        },
        {
            "id": "6",
            "utt": "preço do dólar",
            "intent": "qa_currency",
            "scenario": "qa",
            "partition": "test",
        },
        {
            "id": "7",
            "utt": "define alarme",
            "intent": "alarm_set",
            "scenario": "alarm",
            "partition": "test",
        },
    ]
    caminho.write_text("\n".join(json.dumps(item) for item in linhas), encoding="utf-8")
    return caminho


def test_carregar_massive_arquivo_inexistente(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        carregar_massive(tmp_path / "nao_existe.jsonl")


def test_separacao_fora_do_escopo_nao_vaza_para_treino(tmp_path: Path) -> None:
    arquivo = _criar_jsonl_sintetico(tmp_path / "pt-PT.jsonl")
    dados = carregar_conjunto_dados(arquivo)

    intencoes_treino = set(dados.treino["intencao"])
    assert intencoes_treino.isdisjoint(INTENCOES_FORA_DO_ESCOPO)
    assert ROTULO_FORA_DO_ESCOPO not in intencoes_treino
    assert len(dados.treino) == 2

    assert set(dados.dev["intencao"]) == {"play_music", ROTULO_FORA_DO_ESCOPO}
    assert set(dados.teste["intencao"]) == {"alarm_set", ROTULO_FORA_DO_ESCOPO}


def test_extrair_exemplos_por_intencao(tmp_path: Path) -> None:
    arquivo = _criar_jsonl_sintetico(tmp_path / "pt-PT.jsonl")
    dados = carregar_conjunto_dados(arquivo)
    exemplos = extrair_exemplos_por_intencao(dados.treino)

    assert exemplos == {
        "alarm_set": "acorda-me às 7",
        "weather_query": "qual o tempo hoje",
    }
