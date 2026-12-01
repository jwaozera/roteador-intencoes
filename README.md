# Roteador Híbrido de Intenções

Classificador leve local (`scikit-learn`) na frente de um LLM (Gemini com saída estruturada): mensagens com confiança acima de um limiar calibrado são respondidas em milissegundos a custo zero; apenas casos incertos ou potencialmente fora do escopo são escalados ao LLM.

## Problema

Em plataformas de atendimento conversacional e assistentes virtuais:
- Enviar **100% das mensagens para um LLM** aumenta latência e custo proporcionalmente ao volume.
- Usar **apenas um classificador clássico local** é rápido e barato, mas falha em frases ambíguas e sempre força uma classe conhecida em mensagens **fora do escopo**.

A proposta deste projeto é medir, com dados reais e separação estrita entre `train`, `dev` e `test`, o ponto de equilíbrio entre **redução de chamadas ao LLM** e **qualidade da classificação**.

## Arquitetura

```mermaid
flowchart LR
    A["Mensagem do usuário"] --> B["POST /classify (FastAPI)"]
    B --> C["Classificador local<br/>TF-IDF + LogReg + Platt"]
    C -->|"confiança >= limiar"| D["Resposta local<br/>(rota: local, 0 tokens)"]
    C -->|"confiança < limiar"| E["Gemini API<br/>(enum JSON + cache em disco)"]
    E -->|"sucesso"| F["Resposta LLM<br/>(rota: llm)"]
    E -->|"timeout / erro"| G["Fallback seguro<br/>(rota: local_fallback)"]
```

## Como rodar

```bash
# 1. Instalar dependências (inclui ferramentas de teste e lint)
pip install -e ".[dev]"

# 2. Baixar o dataset MASSIVE 1.1 (pt-PT) e treinar o modelo local calibrado
python scripts/baixar_dados.py && python scripts/treinar.py

# 3. Rodar os testes automatizados (não exige GEMINI_API_KEY)
pytest -v

# 4. Subir a API FastAPI (docs interativos em http://127.0.0.1:8000/docs)
uvicorn roteador.api:app --reload
```

Exemplo de chamada ao endpoint:

```bash
curl -X POST http://127.0.0.1:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"texto": "acorda-me às sete da manhã"}'
```
