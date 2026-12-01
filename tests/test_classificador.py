"""Testes unitários do classificador local com e sem calibração Platt."""

from __future__ import annotations

from pathlib import Path

from roteador.classificador import (
    PredicaoLocal,
    carregar_classificador,
    prever_com_confianca,
    prever_lote_com_confianca,
    salvar_classificador,
    treinar_classificador,
)


def _dataset_sintetico() -> tuple[list[str], list[str]]:
    textos = [
        "acorda-me às sete",
        "define alarme para amanhã",
        "coloca despertador cedo",
        "ativa o alarme das oito",
        "qual a previsão do tempo",
        "vai chover hoje em lisboa",
        "como está o clima agora",
        "temperatura máxima amanhã",
        "toca música eletrónica",
        "coloca uma canção de rock",
        "reproduz a minha playlist",
        "põe som ambiente",
    ]
    rotulos = (
        ["alarm_set"] * 4
        + ["weather_query"] * 4
        + ["play_music"] * 4
    )
    return textos, rotulos


def test_treino_e_predicao_com_calibracao_platt(tmp_path: Path) -> None:
    textos, rotulos = _dataset_sintetico()
    modelo = treinar_classificador(textos, rotulos, calibrar=True, cv_calibracao=2, min_df=1)

    pred = prever_com_confianca(modelo, "acorda-me às seis da manhã")
    assert isinstance(pred, PredicaoLocal)
    assert pred.intencao in {"alarm_set", "weather_query", "play_music"}
    assert 0.0 <= pred.confianca <= 1.0

    caminho = salvar_classificador(modelo, tmp_path / "modelo.joblib")
    recarregado = carregar_classificador(caminho)
    lote = prever_lote_com_confianca(recarregado, ["vai chover hoje", "toca uma música"])
    assert len(lote) == 2
    assert all(0.0 <= item.confianca <= 1.0 for item in lote)


def test_prever_lote_vazio() -> None:
    textos, rotulos = _dataset_sintetico()
    modelo = treinar_classificador(textos, rotulos, calibrar=False, min_df=1)
    assert prever_lote_com_confianca(modelo, []) == []
