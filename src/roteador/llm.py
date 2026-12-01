"""Cliente Gemini com saída estruturada para fallback de classificação de intenções."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from roteador.dados import ROTULO_FORA_DO_ESCOPO


class ErroClassificacaoLLM(RuntimeError):
    """Erro levantado quando o LLM falha por timeout, rede ou resposta inválida."""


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


class CacheDiscoLLM:
    """Cache append-only em JSONL indexado por hash(modelo + prompt + texto)."""

    def __init__(self, caminho: Path | str) -> None:
        self.caminho = Path(caminho)
        self._dados: dict[str, dict[str, object]] = {}
        self._carregar()

    def _carregar(self) -> None:
        if not self.caminho.exists():
            return
        with self.caminho.open("r", encoding="utf-8") as arquivo:
            for linha in arquivo:
                linha = linha.strip()
                if not linha:
                    continue
                registro = json.loads(linha)
                chave = registro.get("chave")
                if isinstance(chave, str):
                    self._dados[chave] = registro

    @staticmethod
    def calcular_chave(modelo: str, prompt_sistema: str, texto: str) -> str:
        payload = f"{modelo}\n{prompt_sistema}\n{texto}".encode()
        return hashlib.sha256(payload).hexdigest()

    def obter(self, chave: str) -> ResultadoLLM | None:
        registro = self._dados.get(chave)
        if registro is None:
            return None
        return ResultadoLLM(
            intencao=str(registro["intencao"]),
            latencia_ms=float(registro.get("latencia_ms", 0.0)),
            tokens_entrada=int(registro.get("tokens_entrada", 0)),
            tokens_saida=int(registro.get("tokens_saida", 0)),
            tokens_total=int(registro.get("tokens_total", 0)),
            cache_hit=True,
        )

    def salvar(self, chave: str, resultado: ResultadoLLM) -> None:
        registro: dict[str, object] = {
            "chave": chave,
            "intencao": resultado.intencao,
            "latencia_ms": resultado.latencia_ms,
            "tokens_entrada": resultado.tokens_entrada,
            "tokens_saida": resultado.tokens_saida,
            "tokens_total": resultado.tokens_total,
        }
        self._dados[chave] = registro
        self.caminho.parent.mkdir(parents=True, exist_ok=True)
        with self.caminho.open("a", encoding="utf-8") as arquivo:
            arquivo.write(json.dumps(registro, ensure_ascii=False) + "\n")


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
        caminho_cache: Path | str | None = None,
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
        self.cache = CacheDiscoLLM(caminho_cache) if caminho_cache is not None else None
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

    @staticmethod
    def _extrair_uso_tokens(resposta: object) -> tuple[int, int, int]:
        uso = getattr(resposta, "usage_metadata", None)
        if uso is None:
            return 0, 0, 0
        entrada = int(getattr(uso, "prompt_token_count", 0) or 0)
        saida = int(getattr(uso, "candidates_token_count", 0) or 0)
        total = int(getattr(uso, "total_token_count", 0) or (entrada + saida))
        return entrada, saida, total

    def classificar(self, texto: str) -> ResultadoLLM:
        """Classifica uma mensagem usando Gemini com saída estruturada e cache opcional."""
        chave = CacheDiscoLLM.calcular_chave(self.modelo, self.prompt_sistema, texto)
        if self.cache is not None:
            em_cache = self.cache.obter(chave)
            if em_cache is not None:
                return em_cache

        inicio = time.perf_counter()
        try:
            resposta = self._chamar_api(texto)
            latencia_ms = (time.perf_counter() - inicio) * 1000.0
            intencao = self._extrair_intencao(getattr(resposta, "text", None))
        except (TimeoutError, json.JSONDecodeError, ValidationError, ValueError) as erro:
            raise ErroClassificacaoLLM(f"Falha ao interpretar resposta do LLM: {erro}") from erro
        except Exception as erro:
            raise ErroClassificacaoLLM(f"Falha na chamada à API do LLM: {erro}") from erro

        tokens_entrada, tokens_saida, tokens_total = self._extrair_uso_tokens(resposta)
        resultado = ResultadoLLM(
            intencao=intencao,
            latencia_ms=round(latencia_ms, 2),
            tokens_entrada=tokens_entrada,
            tokens_saida=tokens_saida,
            tokens_total=tokens_total,
            cache_hit=False,
        )

        if self.cache is not None:
            self.cache.salvar(chave, resultado)
        return resultado
