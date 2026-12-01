"""Baixa o tarball oficial do dataset MASSIVE 1.1 e extrai apenas pt-PT.jsonl."""

from __future__ import annotations

import argparse
import io
import shutil
import tarfile
import urllib.request
from pathlib import Path

URL_MASSIVE_TARBALL = (
    "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
)
ARQUIVO_LOCALE_PADRAO = "pt-PT.jsonl"


def baixar_massive(
    destino: Path = Path("data/pt-PT.jsonl"),
    locale: str = ARQUIVO_LOCALE_PADRAO,
    forcar: bool = False,
) -> Path:
    """Baixa o tarball oficial da Amazon e extrai somente o JSONL do locale pedido."""
    if destino.exists() and not forcar:
        print(f"Arquivo já existe em {destino}. Use --forcar para baixar novamente.")
        return destino

    destino.parent.mkdir(parents=True, exist_ok=True)
    print(f"Baixando MASSIVE 1.1 de {URL_MASSIVE_TARBALL}...")

    with urllib.request.urlopen(URL_MASSIVE_TARBALL, timeout=120) as resposta:
        conteudo = resposta.read()

    print(f"Download concluído ({len(conteudo) / (1024 * 1024):.1f} MB). Extraindo {locale}...")

    with tarfile.open(fileobj=io.BytesIO(conteudo), mode="r:gz") as tar:
        membro_alvo = next(
            (m for m in tar.getmembers() if m.name.endswith(f"/{locale}") or m.name == locale),
            None,
        )
        if membro_alvo is None:
            raise FileNotFoundError(f"Arquivo '{locale}' não encontrado dentro do tarball MASSIVE.")

        extraido = tar.extractfile(membro_alvo)
        if extraido is None:
            raise RuntimeError(f"Não foi possível ler '{membro_alvo.name}' do tarball.")

        with destino.open("wb") as saida:
            shutil.copyfileobj(extraido, saida)

    print(f"Dataset salvo em {destino.resolve()}")
    return destino


def main() -> None:
    parser = argparse.ArgumentParser(description="Baixa o dataset MASSIVE 1.1 (locale pt-PT).")
    parser.add_argument(
        "--destino",
        type=Path,
        default=Path("data/pt-PT.jsonl"),
        help="Caminho de saída do arquivo JSONL.",
    )
    parser.add_argument(
        "--forcar",
        action="store_true",
        help="Sobrescreve o arquivo caso já exista.",
    )
    args = parser.parse_args()
    baixar_massive(destino=args.destino, forcar=args.forcar)


if __name__ == "__main__":
    main()
