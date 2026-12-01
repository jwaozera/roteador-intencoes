# Resultados no conjunto de teste

- **Amostra estratificada:** 600 mensagens (semente fixa `42`)
- **Casos `fora_do_escopo` na amostra:** 49 (8.2%)
- **Limiar escolhido no dev:** `0.60`

| Estratégia | Acurácia | F1-macro | Recall `fora_do_escopo` | % chamadas LLM | Tokens totais | Latência p50 (ms) | Latência p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Somente local (Platt) | 77.17% | 76.21% | 0.00% | 0.0% | 0 | 15.26 | 20.90 |
| Somente LLM (Gemini) | *pendente* | *pendente* | *pendente* | 100.0% | *pendente* | *pendente* | *pendente* |
| Híbrido (limiar=0.60) | *pendente* | *pendente* | *pendente* | *pendente* | *pendente* | *pendente* | *pendente* |

> Defina `GEMINI_API_KEY` no `.env` e execute `python evals/avaliar.py` para preencher as linhas de LLM e Híbrido com cache em disco.
