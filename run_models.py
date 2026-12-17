"""Executa os cenários habilitados em CPU (T15, T16, T17 e T18)."""
import os
if __name__ == "__main__":
    os.environ.setdefault("MPLBACKEND", "Agg")
# Nenhum modelo deve usar acelerador de hardware.
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from read_data import executar as preparar_dados
from src import modelos, analise


def executar(ctx=None):
    """Prepara dados, treina, interpreta RF e registra metadados da execução."""
    if ctx is None or 'splits' not in ctx:
        ctx = preparar_dados(ctx)
    modelos.preparar_modelos(ctx)
    modelos.treinar(ctx)
    # A interpretação requer os modelos RF ajustados em memória.
    modelos.interpretar(ctx)
    analise.exportar(ctx)
    return ctx


if __name__ == '__main__':
    executar()
