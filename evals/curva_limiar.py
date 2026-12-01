"""Varre limiares de confiança no conjunto dev para escolher o corte do roteador."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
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


def plotar_curva(
    df_platt: pd.DataFrame,
    df_bruto: pd.DataFrame,
    limiar_escolhido: float,
    caminho_png: Path,
) -> Path:
    """Plota curva custo (% enviado ao LLM) x acurácia local e captura de fora do escopo."""
    caminho_png.parent.mkdir(parents=True, exist_ok=True)
    platt_valido = df_platt.loc[df_platt["n_local"] > 0]
    bruto_valido = df_bruto.loc[df_bruto["n_local"] > 0]

    ponto = df_platt.loc[df_platt["limiar"] == limiar_escolhido].iloc[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(
        platt_valido["pct_enviado_llm"] * 100,
        platt_valido["acuracia_fatia_local"] * 100,
        marker="o",
        label="TF-IDF + LogReg + Platt (OvR)",
        color="#1f77b4",
    )
    ax1.plot(
        bruto_valido["pct_enviado_llm"] * 100,
        bruto_valido["acuracia_fatia_local"] * 100,
        marker="s",
        linestyle="--",
        label="TF-IDF + LogReg (sem calibração)",
        color="#ff7f0e",
    )
    ax1.scatter(
        [ponto["pct_enviado_llm"] * 100],
        [ponto["acuracia_fatia_local"] * 100],
        color="#d62728",
        s=90,
        zorder=5,
        label=f"Limiar escolhido ({limiar_escolhido:.2f})",
    )
    ax1.set_xlabel("% de mensagens enviadas ao LLM (custo)")
    ax1.set_ylabel("Acurácia na fatia resolvida localmente (%)")
    ax1.set_title("Trade-off no dev: custo x acurácia local")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.plot(
        df_platt["pct_enviado_llm"] * 100,
        df_platt["fora_escopo_escalado"] * 100,
        marker="o",
        label="TF-IDF + LogReg + Platt (OvR)",
        color="#1f77b4",
    )
    ax2.plot(
        df_bruto["pct_enviado_llm"] * 100,
        df_bruto["fora_escopo_escalado"] * 100,
        marker="s",
        linestyle="--",
        label="TF-IDF + LogReg (sem calibração)",
        color="#ff7f0e",
    )
    ax2.scatter(
        [ponto["pct_enviado_llm"] * 100],
        [ponto["fora_escopo_escalado"] * 100],
        color="#d62728",
        s=90,
        zorder=5,
        label=f"Limiar {limiar_escolhido:.2f} ({ponto['fora_escopo_escalado']:.1%})",
    )
    ax2.set_xlabel("% de mensagens enviadas ao LLM (custo)")
    ax2.set_ylabel("% de fora_do_escopo escalado ao LLM")
    ax2.set_title("Captura de casos fora_do_escopo no dev")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(caminho_png, dpi=150)
    plt.close(fig)
    return caminho_png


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
        "--saida-png",
        type=Path,
        default=Path("evals/resultados/curva.png"),
    )
    parser.add_argument(
        "--acuracia-alvo",
        type=float,
        default=0.915,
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
    caminho_png = plotar_curva(df_platt, df_bruto, limiar, args.saida_png)
    print(f"CSV salvo em: {args.saida_csv.resolve()}")
    print(f"Gráfico salvo em: {caminho_png.resolve()}")
    print(f"Limiar recomendado (Platt, alvo >= {args.acuracia_alvo:.1%}): {limiar:.2f}")


if __name__ == "__main__":
    main()
