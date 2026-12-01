"""Testes do ClienteGroq, parse de headers x-ratelimit e fábrica de provedores."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from roteador.config import Configuracoes
from roteador.llm import (
    ClienteGemini,
    ClienteGroq,
    ErroClassificacaoLLM,
    criar_cliente_llm,
    extrair_rate_limit_headers,
)


def _mock_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_extrair_rate_limit_headers() -> None:
    info = extrair_rate_limit_headers(
        {
            "x-ratelimit-limit-requests": "1000",
            "x-ratelimit-remaining-requests": "995",
            "x-ratelimit-reset-requests": "1m20s",
            "x-ratelimit-limit-tokens": "8000",
            "x-ratelimit-remaining-tokens": "6800",
            "x-ratelimit-reset-tokens": "500ms",
        }
    )
    assert info.limit_requests == 1000
    assert info.remaining_requests == 995
    assert info.reset_requests == "1m20s"
    assert info.limit_tokens == 8000
    assert info.remaining_tokens == 6800
    assert info.reset_tokens == "500ms"


def test_cliente_groq_classifica_salva_cache_e_le_headers(tmp_path: Path) -> None:
    chamadas = {"count": 0}

    def responder(request: httpx.Request) -> httpx.Response:
        chamadas["count"] += 1
        corpo = {
            "choices": [{"message": {"content": json.dumps({"intencao": "alarm_set"})}}],
            "usage": {"prompt_tokens": 200, "completion_tokens": 10, "total_tokens": 210},
        }
        return httpx.Response(
            200,
            json=corpo,
            headers={
                "x-ratelimit-limit-requests": "1000",
                "x-ratelimit-remaining-requests": "999",
                "x-ratelimit-limit-tokens": "8000",
                "x-ratelimit-remaining-tokens": "7790",
            },
        )

    cliente = ClienteGroq(
        api_key="chave-teste",
        intencoes_validas=["alarm_set", "weather_query"],
        caminho_cache=tmp_path / "llm.jsonl",
        http_client=_mock_client(responder),
    )

    r1 = cliente.classificar("acorda-me às 7")
    assert r1.intencao == "alarm_set"
    assert r1.tokens_total == 210
    assert r1.cache_hit is False
    assert cliente.ultimo_rate_limit is not None
    assert cliente.ultimo_rate_limit.remaining_requests == 999
    assert chamadas["count"] == 1

    r2 = cliente.classificar("acorda-me às 7")
    assert r2.intencao == "alarm_set"
    assert r2.cache_hit is True
    assert chamadas["count"] == 1


def test_cliente_groq_erro_429_levanta_erro_controlado() -> None:
    def responder(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limit exceeded", headers={"retry-after": "0"})

    cliente = ClienteGroq(
        api_key="chave-teste",
        intencoes_validas=["alarm_set"],
        max_retries_429=0,
        http_client=_mock_client(responder),
    )
    with pytest.raises(ErroClassificacaoLLM):
        cliente.classificar("teste")


def test_cliente_groq_rejeita_intencao_fora_do_enum() -> None:
    def responder(request: httpx.Request) -> httpx.Response:
        corpo = {
            "choices": [{"message": {"content": json.dumps({"intencao": "classe_inventada"})}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55},
        }
        return httpx.Response(200, json=corpo)

    cliente = ClienteGroq(
        api_key="chave-teste",
        intencoes_validas=["alarm_set"],
        http_client=_mock_client(responder),
    )
    with pytest.raises(ErroClassificacaoLLM):
        cliente.classificar("teste")


def test_criar_cliente_llm_seleciona_provedor() -> None:
    cfg_vazia = Configuracoes(
        _env_file=None,
        provedor_llm="groq",
        gemini_api_key="",
        groq_api_key="",
    )
    assert criar_cliente_llm(cfg_vazia, ["alarm_set"]) is None

    cfg_groq = Configuracoes(
        _env_file=None,
        provedor_llm="groq",
        groq_api_key="chave-groq",
    )
    assert isinstance(criar_cliente_llm(cfg_groq, ["alarm_set"]), ClienteGroq)

    cfg_gemini = Configuracoes(
        _env_file=None,
        provedor_llm="gemini",
        gemini_api_key="chave-gemini",
    )
    assert isinstance(criar_cliente_llm(cfg_gemini, ["alarm_set"]), ClienteGemini)
