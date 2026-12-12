"""Analisa métricas e previsões já salvas, sem treinar novamente (slides 14, 17–19)."""
import os
if __name__ == "__main__":
    os.environ.setdefault("MPLBACKEND", "Agg")
import pandas as pd
from src.config import criar_contexto, compactar_resultados
from src import analise


def executar(ctx=None):
    """Gera tabelas e figuras comparativas a partir dos arquivos da execução."""
    if ctx is None:
        ctx = criar_contexto()
    pasta = ctx['RESULTADOS']
    if 'metricas' not in ctx:
        for chave, nome in [('metricas','metricas_folds.csv'), ('previsoes','previsoes.csv')]:
            arquivo = pasta / nome
            if not arquivo.is_file():
                raise FileNotFoundError(f'Execute run_models.py antes: {arquivo}')
            ctx[chave] = pd.read_csv(arquivo)
        for chave, nome in [('metricas_superficiais','metricas_superficiais.csv'),
                            ('previsoes_superficiais','previsoes_superficiais.csv')]:
            if (pasta/nome).is_file():
                ctx[chave] = pd.read_csv(pasta/nome)
    analise.resumir(ctx)
    analise.comparar_publicacoes(ctx)
    print('Pacote atualizado:', compactar_resultados(pasta))
    return ctx


if __name__ == '__main__':
    executar()
