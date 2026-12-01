"""Modelos Pydantic de entrada e saída da API de classificação."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from roteador.roteador import TipoRota


class RequisicaoClassificacao(BaseModel):
    """Payload de entrada do endpoint POST /classify."""

    texto: str = Field(..., min_length=1, max_length=2000, description="Mensagem do usuário.")

    @field_validator("texto")
    @classmethod
    def validar_texto_nao_vazio(cls, valor: str) -> str:
        limpo = valor.strip()
        if not limpo:
            raise ValueError("O campo 'texto' não pode conter apenas espaços.")
        return limpo


class RespostaClassificacao(BaseModel):
    """Resposta estruturada do roteador híbrido de intenções."""

    intent: str = Field(..., description="Intenção final classificada.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confiança do modelo local.")
    route: TipoRota = Field(..., description="Rota executada: local, llm ou local_fallback.")
    latency_ms: float = Field(..., ge=0.0, description="Latência total da classificação em ms.")
    tokens: int = Field(..., ge=0, description="Tokens consumidos pelo LLM (0 na rota local).")


class RespostaHealth(BaseModel):
    """Status de saúde da API."""

    status: str
    modelo_carregado: bool
    llm_habilitado: bool
    limiar_confianca: float
