"""Testes do roteador híbrido cobrindo rotas local, llm e local_fallback (com LLM mockado)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from roteador.llm import CacheDiscoLLM, ErroClassificacaoLLM, ResultadoLLM
from roteador.roteador import RoteadorIntencoes


class _ModeloFalso:
    def __init__(self, probabilidades: list[float], classes: list[str]) -> None:
        self._probs = np.array([probabilidades], dtype=float)
        self.classes_ = np.array(classes)

    def predict_proba(self, textos: list[str]) -> np.ndarray:
        return np.repeat(self._probs, len(textos), axis=0)


class _LLMFalso:
    def __init__(self, intencao: str = "fora_do_escopo", tokens: int = 120) -> None:
        self.intencao = intencao
        self.tokens = tokens
        self.chamadas = 0

    def classificar(self, texto: str) -> ResultadoLLM:
        self.chamadas += 1
        return ResultadoLLM(
            intencao=self.intencao,
            latencia_ms=42.0,
            tokens_entrada=100,
            tokens_saida=20,
            tokens_total=self.tokens,
        )


class _LLMComFalha:
    def classificar(self, texto: str) -> ResultadoLLM:
        raise ErroClassificacaoLLM("timeout simulado")


def test_rota_local_quando_confianca_atinge_limiar() -> None:
    modelo = _ModeloFalso([0.85, 0.15], ["alarm_set", "weather_query"])
    llm = _LLMFalso()
    roteador = RoteadorIntencoes(modelo, limiar_confianca=0.60, cliente_llm=llm)

    res = roteador.classificar("acorda-me às 7")
    assert res.rota == "local"
    assert res.intencao == "alarm_set"
    assert res.confianca == 0.85
    assert res.tokens == 0
    assert llm.chamadas == 0


def test_rota_llm_quando_confianca_abaixo_do_limiar() -> None:
    modelo = _ModeloFalso([0.45, 0.55], ["alarm_set", "weather_query"])
    llm = _LLMFalso(intencao="fora_do_escopo", tokens=150)
    roteador = RoteadorIntencoes(modelo, limiar_confianca=0.60, cliente_llm=llm)

    res = roteador.classificar("como fazer bolo de cenoura")
    assert res.rota == "llm"
    assert res.intencao == "fora_do_escopo"
    assert res.intencao_local == "weather_query"
    assert res.tokens == 150
    assert llm.chamadas == 1


def test_rota_local_fallback_quando_llm_falha() -> None:
    modelo = _ModeloFalso([0.40, 0.60], ["alarm_set", "weather_query"])
    roteador = RoteadorIntencoes(modelo, limiar_confianca=0.80, cliente_llm=_LLMComFalha())

    res = roteador.classificar("vai chover?")
    assert res.rota == "local_fallback"
    assert res.intencao == "weather_query"
    assert res.tokens == 0


def test_rota_local_fallback_sem_cliente_llm() -> None:
    modelo = _ModeloFalso([0.52, 0.48], ["alarm_set", "weather_query"])
    roteador = RoteadorIntencoes(modelo, limiar_confianca=0.75, cliente_llm=None)

    res = roteador.classificar("mensagem ambígua")
    assert res.rota == "local_fallback"
    assert res.intencao == "alarm_set"


def test_limiar_invalido_dispara_erro() -> None:
    modelo = _ModeloFalso([0.5, 0.5], ["a", "b"])
    with pytest.raises(ValueError):
        RoteadorIntencoes(modelo, limiar_confianca=1.5)


def test_cache_disco_llm_persiste_e_recupera(tmp_path: Path) -> None:
    caminho = tmp_path / "llm.jsonl"
    cache = CacheDiscoLLM(caminho)
    chave = CacheDiscoLLM.calcular_chave("gemini-2.5-flash", "prompt", "olá")
    assert cache.obter(chave) is None

    cache.salvar(
        chave,
        ResultadoLLM(
            intencao="alarm_set",
            latencia_ms=100.0,
            tokens_entrada=80,
            tokens_saida=10,
            tokens_total=90,
        ),
    )

    cache_recarregado = CacheDiscoLLM(caminho)
    hit = cache_recarregado.obter(chave)
    assert hit is not None
    assert hit.intencao == "alarm_set"
    assert hit.tokens_total == 90
    assert hit.cache_hit is True
