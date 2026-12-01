"""Lista modelos disponíveis por API key (Gemini e Groq) e sonda rate limits no Groq."""

from __future__ import annotations

import argparse

import httpx
from google import genai

from roteador.config import obter_configuracoes

URL_GROQ_BASE = "https://api.groq.com/openai/v1"


def listar_gemini(api_key: str) -> None:
    """Lista modelos com suporte a generateContent usando a GEMINI_API_KEY."""
    print("=== Google Gemini (AI Studio) ===")
    if not api_key:
        print("GEMINI_API_KEY não configurada no .env.\n")
        return

    client = genai.Client(api_key=api_key)
    modelos = [
        m
        for m in client.models.list()
        if "generateContent" in (getattr(m, "supported_actions", None) or [])
    ]
    print(f"Modelos com generateContent: {len(modelos)}")
    for modelo in sorted(modelos, key=lambda item: getattr(item, "name", "")):
        nome = str(getattr(modelo, "name", "")).removeprefix("models/")
        inp = getattr(modelo, "input_token_limit", "-")
        out = getattr(modelo, "output_token_limit", "-")
        print(f"  - {nome:36s} | ctx_in={inp} | ctx_out={out}")

    print(
        "Nota: a API do Gemini não expõe RPM/TPM/RPD via endpoint; "
        "consulte o painel de Limites de Taxa no Google AI Studio.\n"
    )


def listar_groq(api_key: str, modelo_sonda: str | None = None) -> None:
    """Lista modelos ativos na Groq e opcionalmente sonda headers x-ratelimit-*."""
    print("=== Groq API ===")
    if not api_key:
        print("GROQ_API_KEY não configurada no .env.\n")
        return

    headers = {"Authorization": f"Bearer {api_key}"}
    resp = httpx.get(f"{URL_GROQ_BASE}/models", headers=headers, timeout=15.0)
    resp.raise_for_status()
    modelos = [m for m in resp.json().get("data", []) if m.get("active", True)]

    print(f"Modelos ativos: {len(modelos)}")
    for modelo in sorted(modelos, key=lambda item: item["id"]):
        print(
            f"  - {modelo['id']:36s} | owner={modelo.get('owned_by', '-'):15s} "
            f"| ctx={modelo.get('context_window', '-')}"
        )

    if modelo_sonda:
        print(f"\nSondando rate limits em tempo real para '{modelo_sonda}':")
        sonda = httpx.post(
            f"{URL_GROQ_BASE}/chat/completions",
            headers=headers,
            json={
                "model": modelo_sonda,
                "messages": [{"role": "user", "content": "Responda JSON: {\"ok\": true}"}],
                "temperature": 0,
                "max_completion_tokens": 16,
                "response_format": {"type": "json_object"},
            },
            timeout=15.0,
        )
        print(f"  HTTP status: {sonda.status_code}")
        for chave, valor in sorted(sonda.headers.items()):
            if "ratelimit" in chave.lower() or chave.lower() == "retry-after":
                print(f"  {chave}: {valor}")
    print()


def main() -> None:
    cfg = obter_configuracoes()
    parser = argparse.ArgumentParser(
        description="Lista modelos disponíveis nas APIs Gemini e Groq."
    )
    parser.add_argument(
        "--sondar-groq",
        nargs="?",
        const=cfg.modelo_groq,
        default=None,
        help="Faz 1 chamada mínima ao modelo Groq informado para ler headers x-ratelimit-*.",
    )
    args = parser.parse_args()

    listar_gemini(cfg.gemini_api_key)
    listar_groq(cfg.groq_api_key, modelo_sonda=args.sondar_groq)


if __name__ == "__main__":
    main()
