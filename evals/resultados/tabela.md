# Resultados no conjunto de teste

- **Amostra estratificada:** 300 mensagens (semente fixa `42`)
- **Casos `fora_do_escopo` na amostra:** 24 (8.0%)
- **Limiar escolhido no dev:** `0.60`

| Estratégia | Acurácia | F1-macro | Recall `fora_do_escopo` | % chamadas LLM | Tokens totais | Latência p50 (ms) | Latência p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Somente local (Platt) | 78.67% | 77.66% | 0.00% | 0.0% | 0 | 13.61 | 15.16 |
| Somente LLM (gemini:gemini-3.5-flash-lite) | 79.00% | 81.28% | 45.83% | 96.3% | 345,458 | 744.11 | 3169.97 |
| Híbrido (gemini:gemini-3.5-flash-lite, limiar=0.60) | 82.00% | 83.73% | 20.83% | 33.3% | 119,514 | 16.49 | 915.24 |
