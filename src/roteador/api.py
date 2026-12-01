"""API FastAPI para classificação híbrida de intenções."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from roteador.classificador import carregar_classificador
from roteador.config import Configuracoes, obter_configuracoes
from roteador.dados import carregar_conjunto_dados, extrair_exemplos_por_intencao
from roteador.llm import ClienteGemini
from roteador.roteador import RoteadorIntencoes
from roteador.schemas import (
    RequisicaoClassificacao,
    RespostaClassificacao,
    RespostaHealth,
)


def _construir_roteador_padrao(cfg: Configuracoes) -> RoteadorIntencoes:
    modelo = carregar_classificador(cfg.caminho_modelo)
    cliente_llm = None

    if cfg.gemini_api_key:
        intencoes = [str(c) for c in modelo.classes_]
        exemplos = None
        if cfg.caminho_dados.exists():
            dados = carregar_conjunto_dados(cfg.caminho_dados)
            exemplos = extrair_exemplos_por_intencao(dados.treino)
        cliente_llm = ClienteGemini(
            api_key=cfg.gemini_api_key,
            intencoes_validas=intencoes,
            modelo=cfg.modelo_llm,
            exemplos_por_intencao=exemplos,
            timeout_segundos=cfg.llm_timeout_segundos,
            caminho_cache=cfg.caminho_cache_llm,
        )

    return RoteadorIntencoes(
        modelo_local=modelo,
        limiar_confianca=cfg.limiar_confianca,
        cliente_llm=cliente_llm,
    )


def criar_app(
    roteador: RoteadorIntencoes | None = None,
    configuracoes: Configuracoes | None = None,
) -> FastAPI:
    """Cria a aplicação FastAPI carregando o modelo uma vez no startup."""
    cfg = configuracoes or obter_configuracoes()

    @asynccontextmanager
    async def lifespan(aplicacao: FastAPI) -> AsyncIterator[None]:
        if roteador is not None:
            aplicacao.state.roteador = roteador
        else:
            aplicacao.state.roteador = _construir_roteador_padrao(cfg)
        yield

    aplicacao = FastAPI(
        title="Roteador Híbrido de Intenções",
        description=(
            "Classificador local calibrado (scikit-learn) com fallback para Gemini "
            "em mensagens de baixa confiança."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    @aplicacao.get("/health", response_model=RespostaHealth)
    def health() -> RespostaHealth:
        instancia: RoteadorIntencoes | None = getattr(aplicacao.state, "roteador", None)
        return RespostaHealth(
            status="ok" if instancia is not None else "indisponivel",
            modelo_carregado=instancia is not None,
            llm_habilitado=instancia is not None and instancia.cliente_llm is not None,
            limiar_confianca=instancia.limiar_confianca if instancia else cfg.limiar_confianca,
        )

    @aplicacao.post("/classify", response_model=RespostaClassificacao)
    def classify(payload: RequisicaoClassificacao) -> RespostaClassificacao:
        instancia: RoteadorIntencoes | None = getattr(aplicacao.state, "roteador", None)
        if instancia is None:
            raise HTTPException(status_code=503, detail="Roteador ainda não inicializado.")

        resultado = instancia.classificar(payload.texto)
        return RespostaClassificacao(
            intent=resultado.intencao,
            confidence=resultado.confianca,
            route=resultado.rota,
            latency_ms=resultado.latencia_ms,
            tokens=resultado.tokens,
        )

    return aplicacao


app = criar_app()
