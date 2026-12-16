"""Importa, diagnostica e consolida a base (slides 6, 10–11, 17–18, 20)."""
import os
if __name__ == "__main__":
    os.environ.setdefault("MPLBACKEND", "Agg")
from src.config import criar_contexto
from src import dados


def executar(ctx=None):
    """Executa as seções 2–6 e define os folds da seção 7; não treina modelos."""
    if ctx is None:
        ctx = criar_contexto()
    for etapa in (dados.importar, dados.auditar_estrutura, dados.diagnosticar,
                  dados.documentar_variaveis, dados.agrupar_estudos, dados.analisar_alvo,
                  dados.analisar_profundidade, dados.analisar_camadas,
                  dados.validacao_preliminar, dados.exportar_eda, dados.concluir_eda,
                  dados.consolidar, dados.definir_folds):
        etapa(ctx)
    return ctx


if __name__ == '__main__':
    executar()
