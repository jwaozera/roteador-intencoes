"""Cliente Gemini com saída estruturada para fallback de classificação de intenções."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from roteador.dados import ROTULO_FORA_DO_ESCOPO


class RespostaEstruturadaLLM(BaseModel):
    """Contrato JSON esperado na resposta do modelo generativo."""

    intencao: str = Field(..., min_length=1)


@dataclass(frozen=True)
class ResultadoLLM:
    """Resultado devolvido pelo classificador baseado em LLM."""

    intencao: str
    latencia_ms: float = 0.0
    tokens_entrada: int = 0
    tokens_saida: int = 0
    tokens_total: int = 0
    cache_hit: bool = False


class ClassificadorLLM(Protocol):
    """Protocolo mínimo de um classificador LLM (permite mocks em testes)."""

    def classificar(self, texto: str) -> ResultadoLLM: ...


def construir_prompt_sistema(
    intencoes: list[str],
    exemplos_por_intencao: dict[str, str] | None = None,
) -> str:
    """Monta instrução concisa listando as intenções válidas e um exemplo por classe."""
    linhas = [
        "Você é um classificador de intenções de um assistente virtual em português.",
        "Classifique a mensagem do usuário em EXATAMENTE uma das intenções abaixo.",
        f"Se a mensagem não se encaixar em nenhuma delas, responda '{ROTULO_FORA_DO_ESCOPO}'.",
        "",
        "Intenções permitidas:",
    ]
    for nome in sorted(intencoes):
        if exemplos_por_intencao and nome in exemplos_por_intencao:
            linhas.append(f"- {nome}: ex. \"{exemplos_por_intencao[nome]}\"")
        else:
            linhas.append(f"- {nome}")
    linhas.append(f"- {ROTULO_FORA_DO_ESCOPO}: qualquer assunto fora das intenções acima")
    return "\n".join(linhas)


class ClienteGemini:
    """Cliente de classificação de intenções usando Google Gemini com enum no schema."""

    def __init__(
        self,
        api_key: str,
        intencoes_validas: list[str],
        modelo: str = "gemini-2.5-flash",
        exemplos_por_intencao: dict[str, str] | None = None,
        timeout_segundos: float = 15.0,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY não configurada para chamadas ao LLM.")

        self.modelo = modelo
        self.timeout_segundos = timeout_segundos
        todas_intencoes = sorted(set(intencoes_validas) | {ROTULO_FORA_DO_ESCOPO})
        self.intencoes_validas = todas_intencoes
        self._conjunto_valido = set(todas_intencoes)
        self.prompt_sistema = construir_prompt_sistema(
            [i for i in todas_intencoes if i != ROTULO_FORA_DO_ESCOPO],
            exemplos_por_intencao=exemplos_por_intencao,
        )
        self._schema = types.Schema(
            type=types.Type.OBJECT,
            properties={
                "intencao": types.Schema(
                    type=types.Type.STRING,
                    enum=todas_intencoes,
                )
            },
            required=["intencao"],
        )
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(timeout_segundos * 1000)),
        )

    def _chamar_api(self, texto: str) -> object:
        return self._client.models.generate_content(
            model=self.modelo,
            contents=f"Mensagem do usuário: {texto}",
            config=types.GenerateContentConfig(
                system_instruction=self.prompt_sistema,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=self._schema,
            ),
        )

    def _extrair_intencao(self, texto_resposta: str | None) -> str:
        if not texto_resposta:
            raise ValueError("Resposta vazia devolvida pelo LLM.")
        dados = json.loads(texto_resposta)
        validado = RespostaEstruturadaLLM.model_validate(dados)
        if validado.intencao not in self._conjunto_valido:
            raise ValueError(f"Intenção fora do enum permitido: '{validado.intencao}'.")
        return validado.intencao

    def classificar(self, texto: str) -> ResultadoLLM:
        """Classifica uma mensagem usando Gemini com saída estruturada."""
        resposta = self._chamar_api(texto)
        intencao = self._extrair_intencao(getattr(resposta, "text", None))
        return ResultadoLLM(intencao=intencao)
