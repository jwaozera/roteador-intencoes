# Roteador Híbrido de Intenções

Classificador leve local (`scikit-learn`) na frente de um LLM (Gemini ou Groq com saída estruturada): mensagens com confiança acima de um limiar calibrado são respondidas em milissegundos a custo zero; apenas casos incertos ou potencialmente fora do escopo são escalados ao LLM.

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
    C -->|"confiança < limiar"| E["LLM (Gemini / Groq)<br/>(enum JSON + cache em disco)"]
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

Avaliação na amostra estratificada de **300 mensagens** do split `test` (`24` casos `fora_do_escopo`, 8.0% da amostra, semente `42`), gerada por:

```bash
python evals/avaliar.py --provedor gemini --modelo-llm gemini-3.5-flash-lite --amostra 300 --pausa-segundos 3.5
```

| Estratégia | Acurácia | F1-macro | Recall `fora_do_escopo` | % chamadas LLM | Tokens totais | Latência p50 (ms) | Latência p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Somente local (Platt) | 78.67% | 77.66% | 0.00% | 0.0% | 0 | 13.61 | 15.16 |
| Somente LLM (`gemini-3.5-flash-lite`) | 79.00% | 81.28% | 45.83% | 96.3%* | 345,458 | 744.11 | 3169.97 |
| **Híbrido (`gemini-3.5-flash-lite`, limiar=0.60)** | **82.00%** | **83.73%** | **20.83%** | **33.3%** | **119,514** | **16.49** | **915.24** |

*\*No modo Somente LLM ocorreram 11 falhas/timeouts da API em 300 chamadas (3.7%), reforçando a importância do `local_fallback` em produção.*

**Principais conclusões dos números:**
- **Qualidade superior aos dois extremos:** o roteador híbrido atingiu **82.00% de acurácia** e **83.73% de F1-macro** (+3.33 p.p. sobre o local e +3.00 p.p. sobre o LLM puro). Isso acontece porque o classificador treinado no domínio acerta muito bem os casos confiantes, enquanto o LLM resolve a zona de incerteza.
- **Economia real de custo e latência:** reduziu as chamadas ao LLM para **33.3%** (**-66.7%** de requisições e **-65.4%** de tokens), mantendo a latência mediana (**p50**) em **16.49 ms** (45× menor que o LLM puro) e reduzindo o **p95** de `3170 ms` para `915 ms`.
- **Trade-off honesto em `fora_do_escopo`:** o recall de `fora_do_escopo` subiu de `0.00%` (local) para `20.83%` (híbrido), mas ficou abaixo dos `45.83%` do LLM puro porque parte das mensagens fora do escopo ultrapassou o limiar `0.60` no classificador lexical e não foi escalada.

### Provedores e inspeção de rate limits

O projeto suporta **Google Gemini** (`google-genai`) e **Groq** (`httpx`, compatível com `json_schema` strict + leitura automática dos headers `x-ratelimit-*`). Para listar os modelos disponíveis nas suas chaves e sondar limites em tempo real no Groq:

```bash
python scripts/listar_modelos.py --sondar-groq
```

## Limitações conhecidas

- **Domínio e variante linguística:** o MASSIVE 1.1 representa comandos de **assistente virtual** (alarme, clima, música, agenda) e está em **português europeu (`pt-PT`)**, não em português brasileiro de SAC. O objetivo é validar a arquitetura de roteamento e o método de medição, não o vocabulário específico de um call center.
- **Calibração multiclasse:** como mostrado na curva do `dev`, o `CalibratedClassifierCV(method="sigmoid")` usa *One-vs-Rest* e comprime probabilidades em 54 classes. Em sistemas com muitas classes, **Temperature Scaling** sobre os logits multinomiais tende a preservar melhor o ordenamento.
- **Confiança em `fora_do_escopo`:** mesmo com média menor (`0.508` vs. `0.650`), parte das mensagens fora do escopo ainda recebe confiança alta pelo classificador lexical e não é escalada ao LLM.
- **Amostra de teste:** a avaliação final com LLM usa uma amostra estratificada de 300 exemplos (de 2.974) para equilibrar relevância estatística e o limite de 500 RPD da conta gratuita.

## Referências arquiteturais

Este projeto implementa do zero, de forma enxuta e auditável, padrões utilizados em bibliotecas open-source de produção:
- [`aurelio-labs/semantic-router`](https://github.com/aurelio-labs/semantic-router): roteamento rápido com limiar, calibração Platt (`fit(..., method="platt")`) e tratamento explícito de casos sem match (`None`).
- [`lm-sys/RouteLLM`](https://github.com/lm-sys/RouteLLM): roteamento orientado a curva custo × qualidade entre modelo leve e modelo forte.

## Próximos passos

- Comparar o mesmo conjunto de 300 amostras no Groq (`--provedor groq --modelo-llm qwen/qwen3.8-27b`) usando os headers `x-ratelimit-*`.
- Avaliar **Temperature Scaling** (em vez de Platt OvR) e embeddings leves (`fastembed` / `sentence-transformers`) para aumentar o recall de `fora_do_escopo`.
- Adicionar estimativa de custo financeiro por 100 mil mensagens a partir dos tokens registrados em `cache/llm.jsonl`.
