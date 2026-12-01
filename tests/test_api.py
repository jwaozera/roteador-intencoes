"""Testes de contrato dos endpoints /health e /classify da API FastAPI."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from roteador.api import criar_app
from roteador.llm import ResultadoLLM
from roteador.roteador import RoteadorIntencoes


class _ModeloFalso:
    def __init__(self, probabilidades: list[float], classes: list[str]) -> None:
        self._probs = np.array([probabilidades], dtype=float)
        self.classes_ = np.array(classes)

    def predict_proba(self, textos: list[str]) -> np.ndarray:
        return np.repeat(self._probs, len(textos), axis=0)


class _LLMFalso:
    def classificar(self, texto: str) -> ResultadoLLM:
        return ResultadoLLM(intencao="fora_do_escopo", latencia_ms=35.0, tokens_total=95)


def test_health_endpoint() -> None:
    roteador = RoteadorIntencoes(
        modelo_local=_ModeloFalso([0.9, 0.1], ["alarm_set", "weather_query"]),
        limiar_confianca=0.60,
        cliente_llm=_LLMFalso(),
    )
    app = criar_app(roteador=roteador)
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        corpo = resp.json()
        assert corpo == {
            "status": "ok",
            "modelo_carregado": True,
            "llm_habilitado": True,
            "limiar_confianca": 0.60,
        }


def test_classify_rota_local_retorna_contrato_completo() -> None:
    roteador = RoteadorIntencoes(
        modelo_local=_ModeloFalso([0.88, 0.12], ["alarm_set", "weather_query"]),
        limiar_confianca=0.60,
        cliente_llm=_LLMFalso(),
    )
    app = criar_app(roteador=roteador)
    with TestClient(app) as client:
        resp = client.post("/classify", json={"texto": "acorda-me às seis"})
        assert resp.status_code == 200
        corpo = resp.json()
        assert set(corpo.keys()) == {"intent", "confidence", "route", "latency_ms", "tokens"}
        assert corpo["intent"] == "alarm_set"
        assert corpo["confidence"] == 0.88
        assert corpo["route"] == "local"
        assert corpo["tokens"] == 0


def test_classify_rota_llm_retorna_tokens() -> None:
    roteador = RoteadorIntencoes(
        modelo_local=_ModeloFalso([0.40, 0.60], ["alarm_set", "weather_query"]),
        limiar_confianca=0.75,
        cliente_llm=_LLMFalso(),
    )
    app = criar_app(roteador=roteador)
    with TestClient(app) as client:
        resp = client.post("/classify", json={"texto": "receita de lasanha"})
        assert resp.status_code == 200
        corpo = resp.json()
        assert corpo["intent"] == "fora_do_escopo"
        assert corpo["route"] == "llm"
        assert corpo["tokens"] == 95


def test_classify_rejeita_entrada_vazia_com_422() -> None:
    roteador = RoteadorIntencoes(
        modelo_local=_ModeloFalso([0.9, 0.1], ["alarm_set", "weather_query"]),
        limiar_confianca=0.60,
    )
    app = criar_app(roteador=roteador)
    with TestClient(app) as client:
        assert client.post("/classify", json={"texto": ""}).status_code == 422
        assert client.post("/classify", json={"texto": "   "}).status_code == 422
