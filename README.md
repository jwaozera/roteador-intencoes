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

## Escolha do limiar no `dev` e efeito da calibração

No dataset MASSIVE (`pt-PT`), 6 intenções (`cooking_recipe`, `iot_coffee`, `play_game`, `qa_currency`, `qa_stock`, `transport_ticket`) foram removidas do treino (10.650 exemplos, 54 classes) e remapeadas para `fora_do_escopo` nos splits `dev` e `test`.

Avaliando no `dev` (2.033 mensagens):
- **Acurácia geral do classificador local calibrado (Platt):** `76.34%` (`82.77%` dentro do escopo).
- **Confiança média:** `0.650` para mensagens dentro do escopo vs. `0.508` para `fora_do_escopo`.
- **Limiar escolhido (`0.60`):** resolve **61.5%** das mensagens localmente com **91.8%** de acurácia nessa fatia, escalando **38.5%** do tráfego (e **66.5%** dos casos `fora_do_escopo`) ao LLM.

![Curva de cobertura por acurácia no dev](evals/resultados/curva.png)

> **Achado sobre calibração em 54 classes:** embora a calibração Platt (`CalibratedClassifierCV(method="sigmoid")`) seja uma prática recomendada em roteadores binários/semânticos, com 54 classes o ajuste *One-vs-Rest* do `scikit-learn` comprime as probabilidades máximas (nenhuma previsão passa de `0.95`). No gráfico acima, a `LogisticRegression` multinomial direta atinge acurácia local semelhante com menos chamadas ao LLM em faixas altas (ex.: em `0.70`, envia `37.0%` ao LLM com `93.7%` de acurácia local e `76.6%` de captura de `fora_do_escopo`). Manter a comparação lado a lado no `dev` evita assumir que calibração sempre melhora o corte multiclasse.

### Matriz de confusão (top 15 intenções mais confundidas no `dev`)

![Matriz de confusão](evals/resultados/matriz_confusao.png)

## Resultados no conjunto de teste

Avaliação na amostra estratificada de **600 mensagens** do split `test` (`49` casos `fora_do_escopo`, 8.2% da amostra, semente `42`), gerada por `python evals/avaliar.py`:

| Estratégia | Acurácia | F1-macro | Recall `fora_do_escopo` | % chamadas LLM | Tokens totais | Latência p50 (ms) | Latência p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Somente local (Platt) | 77.17% | 76.21% | 0.00% | 0.0% | 0 | 15.26 | 20.90 |
| Somente LLM (Gemini) | *executar com chave* | *executar com chave* | *executar com chave* | 100.0% | *executar com chave* | *executar com chave* | *executar com chave* |
| Híbrido (limiar=0.60) | *executar com chave* | *executar com chave* | *executar com chave* | *executar com chave* | *executar com chave* | *executar com chave* | *executar com chave* |

> Para reproduzir as linhas completas de **Somente LLM** e **Híbrido**, copie `.env.example` para `.env`, preencha `GEMINI_API_KEY` e execute `python evals/avaliar.py`. As respostas ficam em cache (`cache/llm.jsonl`) para evitar chamadas repetidas.
