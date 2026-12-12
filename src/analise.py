"""Comparações e documentação FAIR (seções 16, 16.1 e 18)."""
import json, platform, os, importlib.util
from importlib.metadata import version
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import psutil
from IPython.display import display
from .config import compactar_resultados, configuracao_modelos


def diferencas_pareadas(p):
    """Gera somente diferenças possíveis entre cenários com resultados."""
    colunas = []
    if 'A' in p.columns:
        for cenario in ('B','C'):
            if cenario in p.columns:
                nome = f'{cenario}_menos_A'
                p[nome] = p[cenario]-p.A
                colunas.append(nome)
    if not colunas:
        return p.iloc[:0].reset_index()
    return p.dropna(subset=colunas, how='all').reset_index()


def resumir(ctx):
    """16. Resultados comparativos e resposta à pergunta."""
    # Dependências explícitas das etapas anteriores.
    ALVO = ctx['ALVO']
    K_EXTERNO = ctx['K_EXTERNO']
    RESULTADOS = ctx['RESULTADOS']
    metricas = ctx['metricas']
    previsoes = ctx['previsoes']

    # Atividade do professor — pp. 14, 19 e 24

    def resumir_metricas():
        """Resume apenas combinações com os três folds concluídos."""
        colunas = ['MAE','RMSE','R2','MAE_estudo','tempo_treino_s','tempo_pred_s']
        g = metricas.groupby(['modelo','cenario'])
        r = g[colunas].agg(['mean','std'])
        r.columns = ['_'.join(c) for c in r.columns]
        r['folds'] = g.fold.nunique()
        return r.loc[r.folds.eq(K_EXTERNO)].reset_index()


    def comparar_cenarios():
        """Calcula diferença de MAE na mesma partição de teste."""
        p = metricas.pivot(index=['modelo','fold'],columns='cenario',values='MAE')
        return diferencas_pareadas(p)


    def comparar_por_estudo():
        """Resume erros por publicação, evitando contar suas linhas como independentes."""
        p = previsoes.assign(erro=(previsoes[ALVO]-previsoes.previsto).abs())
        return p.groupby(['modelo','cenario','fold','grupo']).erro.mean().rename('MAE').reset_index()

    resumo = resumir_metricas(); deltas = comparar_cenarios(); erros_estudos = comparar_por_estudo()
    display(resumo.round(3))
    if not deltas.empty: display(deltas.round(2))
    for nome, tabela in [('resumo_metricas',resumo),('diferencas_pareadas',deltas),('mae_por_estudo',erros_estudos)]:
        tabela.to_csv(RESULTADOS/f'{nome}.csv',index=False)
    if not resumo.empty:
        tabela = resumo.pivot(index='modelo',columns='cenario',values='MAE_mean')
        dispersao = resumo.pivot(index='modelo',columns='cenario',values='MAE_std').reindex_like(tabela)
        tabela.plot.bar(yerr=dispersao,figsize=(10,5),capsize=3)
        plt.ylabel('MAE na escala corrigida'); plt.title('Generalização para amostras profundas (média ± DP)')
        plt.tight_layout(); plt.savefig(RESULTADOS/'mae_cenarios.png',dpi=150); plt.show(); plt.close()
    if (ctx['EXECUTAR_TABPFN'] and ctx['CENARIOS_ATIVOS']['A']
            and not (resumo.modelo.eq('TabPFN_v2') & resumo.cenario.eq('A')).any()):
        print('A comparação principal com o modelo fundacional permanece pendente.')

    ctx.update({
        'deltas': deltas,
        'erros_estudos': erros_estudos,
        'resumo': resumo,
    })
    return ctx


def comparar_publicacoes(ctx):
    """16.1. Comparação por estudo e visualização complementar."""
    # Dependências explícitas das etapas anteriores.
    RESULTADOS = ctx['RESULTADOS']
    erros_estudos = ctx['erros_estudos']
    resumo = ctx['resumo']

    # Atividade do professor — pp. 14 e 19

    def comparar_estudos(tabela):
        """Compara erros A/B/C na mesma publicação de teste."""
        pares = tabela.pivot(index=['modelo','fold','grupo'],columns='cenario',values='MAE')
        return diferencas_pareadas(pares)


    def grafico_log(resumo):
        """Mostra MAE em escala logarítmica sem excluir resultados extremos."""
        tabela = resumo.pivot(index='modelo',columns='cenario',values='MAE_mean')
        if tabela.empty: return
        tabela.plot.bar(figsize=(10,5),logy=True)
        plt.ylabel('MAE na escala corrigida (eixo log)')
        plt.title('Comparação de modelos — escala logarítmica')
        plt.tight_layout(); plt.savefig(RESULTADOS/'mae_cenarios_log.png',dpi=150); plt.show(); plt.close()

    pares_estudos = comparar_estudos(erros_estudos)
    pares_estudos.to_csv(RESULTADOS/'diferencas_por_estudo.csv',index=False)
    mae_global_estudo = erros_estudos.groupby(['modelo','cenario']).MAE.agg(['mean','median','count']).reset_index()
    mae_global_estudo.to_csv(RESULTADOS/'mae_global_por_estudo.csv',index=False)
    display(mae_global_estudo.round(2)); grafico_log(resumo)

    return ctx


def exportar(ctx):
    """18. FAIR, rastreabilidade e pacote de reprodução."""
    # Dependências explícitas das etapas anteriores.
    ALVO = ctx['ALVO']
    ARTIGO = ctx['ARTIGO']
    DOI = ctx['DOI']
    EXECUTAR_TABPFN = ctx['EXECUTAR_TABPFN']
    K_EXTERNO = ctx['K_EXTERNO']
    K_INTERNO = ctx['K_INTERNO']
    LIMIAR = ctx['LIMIAR']
    PREDITORES = ctx['PREDITORES']
    RESULTADOS = ctx['RESULTADOS']
    SEED = ctx['SEED']
    dicionario = ctx['dicionario']
    identidade = ctx['identidade']
    metricas = ctx['metricas']
    status_unidade = ctx['status_unidade']

    # Atividade do professor — pp. 13, 17–19

    def versoes_experimento():
        """Registra dependências instaladas e ausentes."""
        pacotes = ['numpy','pandas','matplotlib','openpyxl','scikit-learn','xgboost','lightgbm','catboost','tabpfn','torch','psutil']
        return {k:version(k) if importlib.util.find_spec('sklearn' if k=='scikit-learn' else k) else 'não instalado' for k in pacotes}


    def exportar_experimento():
        """Cria metadados, dicionário e instruções do pacote experimental."""
        libs = versoes_experimento()
        try:
            import torch
            gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'não disponível'
        except ImportError: gpu = 'não disponível'
        tabpfn = configuracao_modelos(ctx)['TabPFN_v2']['parametros']
        meta = {'fonte':f'https://doi.org/{DOI}','preprint':f'https://doi.org/{ARTIGO}', 'versao_fonte':'v1',
            'licenca_dados':'CC BY 4.0','licenca_codigo':'pendente', 'arquivo':identidade,
            'alvo':ALVO,'unidade':status_unidade,'limiar_cm':LIMIAR,'preditores':PREDITORES,
            'transformacao':'log1p, inversa expm1, métricas em escala original','seed':SEED,
            'folds_externos':K_EXTERNO,'folds_internos':K_INTERNO,
            'cenarios':{k:v for k,v in {'A':'superficial','B':'superficial + profundo','C':'mesmo n de A com profundos substituindo superficiais'}.items() if ctx['CENARIOS_ATIVOS'][k]},
            'cenarios_ativos':ctx['CENARIOS_ATIVOS'],
            'python':platform.python_version(),'sistema':platform.platform(),'cpu':platform.processor(),
            'cpu_logicos':os.cpu_count(),'ram_GiB':psutil.virtual_memory().total/2**30,'gpu_disponivel_no_ambiente':gpu,'dispositivo_experimentos':'cpu',
            'bibliotecas': libs,
            'treinamento_por_fold': [
                {'fold':int(r.fold), 'cenario':r.cenario, 'superficiais':int(r.n-r.profundos),
                 'profundos':int(r.profundos), 'total':int(r.n)}
                for r in ctx['resumo_folds'].query("papel == 'treino'").itertuples(index=False)
            ],
            'estrategia_amostragem': 'A/B integrais por camada; C, se ativo, amostra superficiais por publicacao, sem reposicao',
            'sensibilidade_profundidade': 'intervalos profundos observados fora das publicacoes de teste, apenas covariaveis; extrapolacao para A',
            'tabpfn_max_registros_por_bloco': ctx['TABPFN_MAX_REGISTROS'],
            'tabpfn_agregacao': ctx['TABPFN_AGREGACAO'],
            'tabpfn_particionamento': 'permutacao dos indices com seed + fold; array_split em blocos equilibrados e disjuntos',
            'tabpfn_escala_agregacao': 'original, apos inversao do alvo',
            'tabpfn_tempos': 'soma dos ajustes e das predicoes por bloco; exclui coleta de lixo',
            'modelos_ativos': ctx['MODELOS_ATIVOS'],
            'tabpfn_solicitado': EXECUTAR_TABPFN,
            'tabpfn_device': tabpfn['device'],
            'tabpfn_estimadores': ctx['TABPFN_ESTIMADORES'],
            'tabpfn_threads': ctx['TABPFN_THREADS'],
            'tabpfn_lote_predicao': ctx['TABPFN_LOTE'],
            'tabpfn_ignore_pretraining_limits': tabpfn['ignore_pretraining_limits'],
            'tabpfn_fit_mode': tabpfn['fit_mode'],
            'tabpfn_memory_saving_mode': tabpfn['memory_saving_mode'],
            'tabpfn_n_jobs': tabpfn['n_jobs'],
            'tabpfn_pesos': 'v2 regressor; acesso/licença próprios; sem fine-tuning',
            'busca':'2 configurações x 2 folds internos + refit por baseline','metricas':'MAE, RMSE, R2, MAE_estudo',
            'status':'exploratório; unidade por registro e independência de campanhas pendentes; sem teste externo prospectivo',
            'modelos_folds_concluidos':metricas.groupby('modelo').size().to_dict(), 'comparacao_por_estudo':'diferencas_por_estudo.csv e mae_global_por_estudo.csv'}
        (RESULTADOS/'metadados.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
        (RESULTADOS/'requirements.txt').write_text('\n'.join(f'{k}=={v}' for k,v in libs.items() if v!='não instalado')+'\n',encoding='utf-8')
        dic = dicionario.copy(); dic['papel_experimento'] = 'excluído/diagnóstico'
        dic.loc[PREDITORES,'papel_experimento'] = 'preditor'; dic.loc[ALVO,'papel_experimento'] = 'alvo corrigido; unidade a auditar'
        dic.to_csv(RESULTADOS/'dicionario.csv')
        (RESULTADOS/'README.md').write_text(f"""# Experimentos de generalização vertical — 219044
Fonte: Wu et al. (2026), https://doi.org/{DOI}, CC BY 4.0; preprint https://doi.org/{ARTIGO}. Atribuir autores e fontes primárias. Excel bruto não incluído.
Obtenha o Excel em data/. Execute read_data.py, run_models.py e analyze_results.py na raiz, ou abra o notebook em notebooks/ e execute §§0–19 em ordem. No Colab, use CPU (sem acelerador), execute a instalação antes da seção 0 e obtenha acesso aos pesos TabPFN v2. Em execução local, instale as dependências e use CPU. Os modelos recebem os mesmos registros elegíveis de cada cenário. O TabPFN divide o treino em blocos disjuntos, processa cada bloco sequencialmente em CPU e combina as previsões pela média na escala original. A predição continua em pequenos lotes. As configurações efetivas estão em metadados.json. Consulte falhas.csv. Não interpretar como comparação completa se houver falhas.
O alvo é abundance_corrected; status de unidade: {status_unidade}. Para confirmação por ID, forneça data/unidades_confirmadas.csv conforme §12. Não usar resultados exploratórios como medições validadas de contaminação. O hash da cópia usada está nos metadados; não se exige igualdade com o arquivo oficial para esta execução autorizada.
Cenários ativos e divisão por publicações: §13 e metadados.json. Comparações entre cenários só são preenchidas quando há pares disponíveis. IDs, métricas, previsões, parâmetros, tempos, falhas, importância e sensibilidade estão em CSV; versões e configuração em JSON. Não há inferência causal nem equivalência estatística. Licença do código, repositório público/DOI e avaliação pelo especialista pendentes.
""",encoding='utf-8')
        compactar_resultados(RESULTADOS)

    exportar_experimento()
    print('Pacote:', RESULTADOS/'resultados_experimentos_profundidade.zip')
    return ctx
