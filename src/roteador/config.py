"""Configurações da aplicação carregadas via variáveis de ambiente."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Configuracoes(BaseSettings):
    """Parâmetros globais do roteador híbrido de intenções."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    provedor_llm: Literal["gemini", "groq"] = Field(
        default="gemini",
        description="Provedor LLM ativo para fallback: 'gemini' ou 'groq'.",
    )
    gemini_api_key: str = Field(default="", description="Chave da API do Google Gemini.")
    modelo_llm: str = Field(
        default="gemini-3.5-flash-lite",
        description="Identificador do modelo Gemini usado no fallback.",
    )
    groq_api_key: str = Field(default="", description="Chave da API da Groq.")
    modelo_groq: str = Field(
        default="qwen/qwen3.8-27b",
        description="Identificador do modelo Groq usado no fallback.",
    )
    limiar_confianca: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
        description="Confiança mínima do classificador local para evitar chamada ao LLM.",
    )
    llm_timeout_segundos: float = Field(
        default=15.0,
        gt=0.0,
        description="Tempo máximo de espera (s) para resposta do LLM.",
    )
    caminho_dados: Path = Field(
        default=Path("data/pt-PT.jsonl"),
        description="Caminho do arquivo JSONL do dataset MASSIVE.",
    )
    caminho_modelo: Path = Field(
        default=Path("models/classificador.joblib"),
        description="Caminho do artefato serializado do classificador local.",
    )
    caminho_cache_llm: Path = Field(
        default=Path("cache/llm.jsonl"),
        description="Caminho do arquivo de cache em disco das chamadas ao LLM.",
    )


@lru_cache(maxsize=1)
def obter_configuracoes() -> Configuracoes:
    """Retorna a instância singleton das configurações."""
    return Configuracoes()
