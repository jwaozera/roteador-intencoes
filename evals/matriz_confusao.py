"""Gera a matriz de confusão das intenções mais confundidas no conjunto dev."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from roteador.classificador import carregar_classificador, prever_lote_com_confianca
from roteador.config import obter_configuracoes
from roteador.dados import ROTULO_FORA_DO_ESCOPO, carregar_conjunto_dados


def gerar_matriz_confusao(
    caminho_dados: Path,
    caminho_modelo: Path,
    caminho_saida: Path,
    top_n: int = 15,
) -> Path:
    """Plota matriz de confusão normalizada para as top_n intenções com mais erros no dev."""
    dados = carregar_conjunto_dados(caminho_dados)
    modelo = carregar_classificador(caminho_modelo)

    dev_dentro = dados.dev.loc[dados.dev["intencao"] != ROTULO_FORA_DO_ESCOPO]
    y_true = dev_dentro["intencao"].to_numpy()
    predicoes = prever_lote_com_confianca(modelo, dev_dentro["texto"].tolist())
    y_pred = np.array([p.intencao for p in predicoes])

    erros_por_classe: dict[str, int] = {}
    for real, previsto in zip(y_true, y_pred, strict=True):
        if real != previsto:
            erros_por_classe[str(real)] = erros_por_classe.get(str(real), 0) + 1

    mais_confundidas = sorted(
        erros_por_classe,
        key=lambda classe: erros_por_classe[classe],
        reverse=True,
    )[:top_n]

    mascara = np.isin(y_true, mais_confundidas)
    cm = confusion_matrix(
        y_true[mascara],
        y_pred[mascara],
        labels=mais_confundidas,
        normalize="true",
    )

    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 9))
    imagem = ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(imagem, ax=ax, fraction=0.046, pad=0.04, label="Proporção por classe real")

    ax.set_xticks(np.arange(len(mais_confundidas)))
    ax.set_yticks(np.arange(len(mais_confundidas)))
    ax.set_xticklabels(mais_confundidas, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(mais_confundidas, fontsize=8)
    ax.set_xlabel("Intenção prevista")
    ax.set_ylabel("Intenção real")
    titulo = f"Matriz de confusão (top {len(mais_confundidas)} intenções com mais erros no dev)"
    ax.set_title(titulo)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            valor = cm[i, j]
            if valor >= 0.05:
                cor = "white" if valor > 0.5 else "black"
                ax.text(j, i, f"{valor:.2f}", ha="center", va="center", color=cor, fontsize=7)

    fig.tight_layout()
    fig.savefig(caminho_saida, dpi=150)
    plt.close(fig)
    return caminho_saida


def main() -> None:
    cfg = obter_configuracoes()
    parser = argparse.ArgumentParser(description="Gera matriz de confusão do classificador no dev.")
    parser.add_argument("--dados", type=Path, default=cfg.caminho_dados)
    parser.add_argument("--modelo", type=Path, default=cfg.caminho_modelo)
    parser.add_argument(
        "--saida",
        type=Path,
        default=Path("evals/resultados/matriz_confusao.png"),
    )
    parser.add_argument("--top-n", type=int, default=15)
    args = parser.parse_args()

    saida = gerar_matriz_confusao(args.dados, args.modelo, args.saida, top_n=args.top_n)
    print(f"Matriz de confusão salva em: {saida.resolve()}")


if __name__ == "__main__":
    main()
