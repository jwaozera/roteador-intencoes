"""Varre limiares de confiança no conjunto dev para escolher o corte do roteador."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from roteador.classificador import (
    carregar_classificador,
    prever_lote_com_confianca,
    treinar_classificador,
)
from roteador.config import obter_configuracoes
from roteador.dados import ROTULO_FORA_DO_ESCOPO, carregar_conjunto_dados

LIMIARES_PADRAO = tuple(round(0.30 + 0.05 * i, 2) for i in range(14))


def varrer_limiares(
    modelo: object,
    textos_dev: list[str],
    rotulos_dev: list[str],
    limiares: tuple[float, ...] = LIMIARES_PADRAO,
    identificador: str = "platt",
) -> pd.DataFrame:
    """Calcula cobertura local, % enviado ao LLM e acurácia na fatia local por limiar."""
    predicoes = prever_lote_com_confianca(modelo, textos_dev)
    y_pred = np.array([p.intencao for p in predicoes])
    confiancas = np.array([p.confianca for p in predicoes])
    y_true = np.array(rotulos_dev)
    mascara_fora = y_true == ROTULO_FORA_DO_ESCOPO

    linhas: list[dict[str, float | str | int]] = []
    total = len(y_true)
    total_fora = int(np.sum(mascara_fora))

    for limiar in limiares:
        local = confiancas >= limiar
        n_local = int(np.sum(local))
        cobertura = n_local / total if total else 0.0
        pct_llm = 1.0 - cobertura
        acuracia_local = float(np.mean(y_pred[local] == y_true[local])) if n_local > 0 else 1.0
        fora_enviado_llm = (
            float(np.sum((~local) & mascara_fora) / total_fora) if total_fora > 0 else 0.0
        )

        linhas.append(
            {
                "modelo": identificador,
                "limiar": limiar,
                "n_local": n_local,
                "cobertura_local": round(cobertura, 4),
                "pct_enviado_llm": round(pct_llm, 4),
                "acuracia_fatia_local": round(acuracia_local, 4),
                "fora_escopo_escalado": round(fora_enviado_llm, 4),
            }
        )

    return pd.DataFrame(linhas)


def escolher_limiar(df_curva: pd.DataFrame, acuracia_minima: float = 0.90) -> float:
    """Seleciona o menor limiar que atinge a acurácia mínima desejada na fatia local."""
    candidatos = df_curva.loc[
        (df_curva["n_local"] > 0) & (df_curva["acuracia_fatia_local"] >= acuracia_minima)
    ]
    if candidatos.empty:
        melhor = df_curva.sort_values("acuracia_fatia_local", ascending=False).iloc[0]
        return float(melhor["limiar"])
    return float(candidatos.sort_values("limiar", ascending=True).iloc[0]["limiar"])


def main() -> None:
    cfg = obter_configuracoes()
    parser = argparse.ArgumentParser(description="Varre limiares de confiança no dev.")
    parser.add_argument("--dados", type=Path, default=cfg.caminho_dados)
    parser.add_argument("--modelo", type=Path, default=cfg.caminho_modelo)
    parser.add_argument(
        "--saida-csv",
        type=Path,
        default=Path("evals/resultados/curva_limiar.csv"),
    )
    parser.add_argument(
        "--acuracia-alvo",
        type=float,
        default=0.90,
        help="Acurácia mínima desejada na fatia resolvida localmente.",
    )
    args = parser.parse_args()

    dados = carregar_conjunto_dados(args.dados)
    textos_dev = dados.dev["texto"].tolist()
    rotulos_dev = dados.dev["intencao"].tolist()

    modelo_platt = carregar_classificador(args.modelo)
    df_platt = varrer_limiares(modelo_platt, textos_dev, rotulos_dev, identificador="platt")

    modelo_bruto = treinar_classificador(
        dados.treino["texto"].tolist(),
        dados.treino["intencao"].tolist(),
        calibrar=False,
    )
    df_bruto = varrer_limiares(
        modelo_bruto,
        textos_dev,
        rotulos_dev,
        identificador="sem_calibracao",
    )

    df_completo = pd.concat([df_platt, df_bruto], ignore_index=True)
    args.saida_csv.parent.mkdir(parents=True, exist_ok=True)
    df_completo.to_csv(args.saida_csv, index=False)

    limiar = escolher_limiar(df_platt, acuracia_minima=args.acuracia_alvo)
    print(f"CSV salvo em: {args.saida_csv.resolve()}")
    print(f"\nCurva no dev (modelo calibrado Platt) — alvo >= {args.acuracia_alvo:.0%}:")
    print(df_platt.to_string(index=False))
    print("\nCurva no dev (sem calibração):")
    print(df_bruto.to_string(index=False))
    print(f"\nLimiar recomendado (Platt): {limiar:.2f}")


if __name__ == "__main__":
    main()
