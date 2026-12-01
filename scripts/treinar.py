"""Treina o classificador local (com calibração Platt) e salva em disco."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from roteador.classificador import (
    prever_lote_com_confianca,
    salvar_classificador,
    treinar_classificador,
)
from roteador.config import obter_configuracoes
from roteador.dados import ROTULO_FORA_DO_ESCOPO, carregar_conjunto_dados


def avaliar_no_dev(
    modelo: object,
    textos_dev: list[str],
    rotulos_dev: list[str],
) -> dict[str, float]:
    """Calcula métricas resumidas do classificador local no conjunto dev."""
    predicoes = prever_lote_com_confianca(modelo, textos_dev)
    y_pred = np.array([p.intencao for p in predicoes])
    confiancas = np.array([p.confianca for p in predicoes])
    y_true = np.array(rotulos_dev)

    mascara_dentro = y_true != ROTULO_FORA_DO_ESCOPO
    mascara_fora = ~mascara_dentro

    acuracia_geral = float(np.mean(y_pred == y_true))
    acuracia_dentro = float(np.mean(y_pred[mascara_dentro] == y_true[mascara_dentro]))
    conf_media_dentro = float(np.mean(confiancas[mascara_dentro]))
    conf_media_fora = float(np.mean(confiancas[mascara_fora])) if np.any(mascara_fora) else 0.0

    return {
        "acuracia_geral": acuracia_geral,
        "acuracia_dentro_escopo": acuracia_dentro,
        "confianca_media_dentro": conf_media_dentro,
        "confianca_media_fora": conf_media_fora,
    }


def main() -> None:
    cfg = obter_configuracoes()
    parser = argparse.ArgumentParser(description="Treina e persiste o classificador local.")
    parser.add_argument("--dados", type=Path, default=cfg.caminho_dados)
    parser.add_argument("--saida", type=Path, default=cfg.caminho_modelo)
    parser.add_argument(
        "--sem-calibracao",
        action="store_true",
        help="Desativa a calibração Platt (CalibratedClassifierCV).",
    )
    args = parser.parse_args()

    dados = carregar_conjunto_dados(args.dados)
    textos_treino = dados.treino["texto"].tolist()
    rotulos_treino = dados.treino["intencao"].tolist()
    textos_dev = dados.dev["texto"].tolist()
    rotulos_dev = dados.dev["intencao"].tolist()

    calibrar = not args.sem_calibracao
    print(
        f"Treinando classificador (calibracao_platt={calibrar}) com "
        f"{len(textos_treino)} exemplos e {dados.treino['intencao'].nunique()} intenções..."
    )
    modelo = treinar_classificador(textos_treino, rotulos_treino, calibrar=calibrar)

    metricas = avaliar_no_dev(modelo, textos_dev, rotulos_dev)
    print(f"Dev | acurácia geral (com fora_do_escopo): {metricas['acuracia_geral']:.2%}")
    print(f"Dev | acurácia dentro do escopo:           {metricas['acuracia_dentro_escopo']:.2%}")
    print(f"Dev | confiança média (dentro do escopo):  {metricas['confianca_media_dentro']:.3f}")
    print(f"Dev | confiança média (fora do escopo):    {metricas['confianca_media_fora']:.3f}")

    caminho_salvo = salvar_classificador(modelo, args.saida)
    print(f"Modelo salvo em: {caminho_salvo.resolve()}")


if __name__ == "__main__":
    main()
