"""Roteador híbrido: decide entre classificador local e fallback LLM pelo limiar."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Literal

from roteador.classificador import prever_com_confianca
from roteador.llm import ClassificadorLLM, ErroClassificacaoLLM

logger = logging.getLogger(__name__)

TipoRota = Literal["local", "llm", "local_fallback"]


@dataclass(frozen=True)
class ResultadoRoteamento:
    """Saída unificada de uma classificação pelo roteador híbrido."""

    intencao: str
    confianca: float
    rota: TipoRota
    latencia_ms: float
    tokens: int = 0
    intencao_local: str | None = None
    cache_hit: bool = False
    latencia_llm_ms: float = 0.0


class RoteadorIntencoes:
    """Encaminha mensagens de alta confiança ao modelo local e escala o restante ao LLM."""

    def __init__(
        self,
        modelo_local: Any,
        limiar_confianca: float,
        cliente_llm: ClassificadorLLM | None = None,
    ) -> None:
        if not 0.0 <= limiar_confianca <= 1.0:
            raise ValueError("limiar_confianca deve estar entre 0.0 e 1.0.")
        self.modelo_local = modelo_local
        self.limiar_confianca = limiar_confianca
        self.cliente_llm = cliente_llm

    def classificar(self, texto: str) -> ResultadoRoteamento:
        """Classifica a mensagem decidindo entre rota local, LLM ou fallback seguro."""
        inicio = time.perf_counter()
        pred_local = prever_com_confianca(self.modelo_local, texto)

        if pred_local.confianca >= self.limiar_confianca:
            latencia_ms = (time.perf_counter() - inicio) * 1000.0
            return ResultadoRoteamento(
                intencao=pred_local.intencao,
                confianca=round(pred_local.confianca, 4),
                rota="local",
                latencia_ms=round(latencia_ms, 2),
                tokens=0,
                intencao_local=pred_local.intencao,
            )

        if self.cliente_llm is None:
            latencia_ms = (time.perf_counter() - inicio) * 1000.0
            return ResultadoRoteamento(
                intencao=pred_local.intencao,
                confianca=round(pred_local.confianca, 4),
                rota="local_fallback",
                latencia_ms=round(latencia_ms, 2),
                tokens=0,
                intencao_local=pred_local.intencao,
            )

        try:
            res_llm = self.cliente_llm.classificar(texto)
            latencia_ms = (time.perf_counter() - inicio) * 1000.0
            return ResultadoRoteamento(
                intencao=res_llm.intencao,
                confianca=round(pred_local.confianca, 4),
                rota="llm",
                latencia_ms=round(latencia_ms, 2),
                tokens=res_llm.tokens_total,
                intencao_local=pred_local.intencao,
                cache_hit=res_llm.cache_hit,
                latencia_llm_ms=res_llm.latencia_ms,
            )
        except (ErroClassificacaoLLM, Exception) as erro:
            logger.warning("Fallback para predição local após falha do LLM: %s", erro)
            latencia_ms = (time.perf_counter() - inicio) * 1000.0
            return ResultadoRoteamento(
                intencao=pred_local.intencao,
                confianca=round(pred_local.confianca, 4),
                rota="local_fallback",
                latencia_ms=round(latencia_ms, 2),
                tokens=0,
                intencao_local=pred_local.intencao,
            )
