"""Apresentação do notebook conforme a configuração e os resultados da execução."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown


ROTULOS = {'Mediana':'Mediana', 'RF':'Random Forest', 'XGBoost':'XGBoost',
           'LightGBM':'LightGBM', 'CatBoost':'CatBoost', 'MLP':'MLP', 'TabPFN_v2':'TabPFN v2'}
TRADICIONAIS = ('RF','XGBoost','LightGBM','CatBoost','MLP')
CENARIOS = {'A':'Treino exclusivamente superficial.',
            'B':'Treino com todas as amostras superficiais e profundas elegíveis.',
            'C':'Treino com amostras superficiais e profundas, mantendo a quantidade de um treino exclusivamente superficial.'}


def selecionados(ctx):
    """Retorna a seleção efetiva, respeitando o controle de execução existente."""
    modelos = [m for m, ativo in ctx['MODELOS_ATIVOS'].items()
               if ativo and (m != 'TabPFN_v2' or ctx['EXECUTAR_TABPFN'])]
    cenarios = [c for c, ativo in ctx['CENARIOS_ATIVOS'].items() if ativo]
    return modelos, cenarios


def descrever(ctx, etapa):
    """Emite somente as descrições aplicáveis à seleção atual."""
    modelos, cenarios = selecionados(ctx)
    tradicionais = [m for m in modelos if m in TRADICIONAIS]
    linhas = []
    if etapa == 'configuracao':
        linhas = ['**Modelos selecionados:** ' + (', '.join(ROTULOS[m] for m in modelos) or 'nenhum') + '.',
                  '**Cenários selecionados:** ' + (', '.join(cenarios) or 'nenhum') + '.',
                  f'**Folds externos:** {ctx["K_EXTERNO"]}.']
        if tradicionais:
            linhas.append(f'**Folds internos:** {ctx["K_INTERNO"]}.')
        if 'TabPFN_v2' in modelos:
            linhas.append('Verificar acesso e licença dos pesos pré-treinados antes da execução.')
    elif etapa == 'cenarios':
        linhas = [f'**Cenário {c}:** {CENARIOS[c]}' for c in cenarios]
        linhas.append('Teste principal profundo, com os mesmos registros para os modelos de cada fold.')
        if 'A' in cenarios:
            linhas.append('Teste complementar superficial nas mesmas publicações reservadas, reutilizando os ajustes do cenário A; métricas separadas por camada.')
    elif etapa == 'modelos':
        if 'Mediana' in modelos:
            linhas.append('**Mediana:** referência sem preditores, na escala original.')
        if tradicionais:
            linhas.append('**Modelos tradicionais:** ' + ', '.join(ROTULOS[m] for m in tradicionais) + '. Busca de hiperparâmetros por publicação, somente no treino, seguida de refit.')
        if tradicionais and ctx['USAR_BLOCOS_MODELOS_TRADICIONAIS']:
            linhas.append(f'Modelos tradicionais: blocos disjuntos de até {ctx["TRADICIONAIS_MAX_REGISTROS"]} registros, inclusive na validação interna; média das previsões na escala original.')
        if tradicionais or 'TabPFN_v2' in modelos:
            linhas.append(
                'Imputação, escala e one-hot ajustados no treino; ' +
                ('transformação logarítmica do alvo e inversão na predição.'
                if ctx['USAR_LOG_ALVO']
                else 'alvo mantido na escala original.')
            )
        if 'TabPFN_v2' in modelos:
            linhas.append(f'**TabPFN v2** ([Hollmann et al., 2025](https://doi.org/10.1038/s41586-024-08328-6)): pesos pré-treinados, sem fine-tuning ou busca; CPU, {ctx["TABPFN_ESTIMADORES"]} estimador(es) por bloco disjunto de até {ctx["TABPFN_MAX_REGISTROS"]} registros. Média das previsões na escala original; não é treino incremental.')
    elif etapa == 'treinamento':
        if 'TabPFN_v2' in modelos:
            linhas.append(f'TabPFN v2: predição em lotes de {ctx["TABPFN_LOTE"]}, liberação sequencial dos blocos e agregação na escala original; falha de um bloco invalida a avaliação.')
    elif etapa == 'interpretabilidade':
        aplicaveis = [c for c in cenarios if c in ('A','B')]
        if 'RF' in modelos and aplicaveis:
            linhas.append('**Random Forest — cenários ' + ', '.join(aplicaveis) + ':** permutação agrupada no teste e variação conjunta dos limites 20–30 e 30–40 cm, quando observados fora das publicações de teste; não utiliza seus alvos.')
            if 'A' in aplicaveis:
                linhas.append('No treino exclusivamente superficial, a sensibilidade é um diagnóstico de extrapolação.')
        else:
            linhas.append('A análise predefinida de interpretabilidade e sensibilidade não se aplica à seleção atual (T18).')
    elif etapa == 'rastreabilidade':
        linhas = ['**Marcos T15, T16 e T18 — seleção efetiva:**']
        linhas.append('Baselines otimizados: ' + (', '.join(ROTULOS[m] for m in tradicionais) if tradicionais else 'requisito não avaliado nesta execução') + '.')
        linhas.append('Modelo fundacional: ' + ('TabPFN v2' if 'TabPFN_v2' in modelos else 'requisito não avaliado nesta execução') + '.')
        if 'RF' in modelos and any(c in ('A','B') for c in cenarios):
            linhas.append('Interpretabilidade e sensibilidade: Random Forest; conferir resultados exportados.')
        else:
            linhas.append('Interpretabilidade e sensibilidade: requisito não avaliado nesta execução.')
    if linhas:
        display(Markdown('  \n'.join(linhas)))


def carregar_sintese(ctx):
    """Lê e valida resultados da seleção atual."""
    pasta = ctx['RESULTADOS']
    modelos, cenarios = selecionados(ctx)
    meta = json.loads((pasta / 'metadados.json').read_text(encoding='utf-8'))
    if (set(modelos) != {m for m, ativo in meta.get('modelos_ativos', {}).items() if ativo}
            or set(cenarios) != {c for c, ativo in meta.get('cenarios_ativos', {}).items() if ativo}
            or int(meta['folds_externos']) != ctx['K_EXTERNO']):
        raise ValueError('Os resultados exportados não correspondem à seleção atual. Execute as seções 7–9 antes da síntese.')
    def filtrar(tabela):
        return tabela.loc[tabela.modelo.isin(modelos) & tabela.cenario.isin(cenarios)].copy()
    metricas = filtrar(pd.read_csv(pasta / 'metricas_folds.csv'))
    chave = ['modelo', 'cenario', 'fold']
    if metricas.duplicated(chave).any():
        raise ValueError('Há avaliações duplicadas em metricas_folds.csv.')
    folds_esperados = set(range(1, int(meta['folds_externos']) + 1))
    completas = metricas.groupby(['modelo', 'cenario']).filter(
        lambda g: set(g['fold']) == folds_esperados
        and np.isfinite(g[['MAE', 'RMSE', 'R2']]).all().all()
    ).copy()
    if completas.empty:
        raise ValueError('Nenhuma combinação selecionada com todos os folds e métricas válidas.')
    campos = ['MAE', 'RMSE', 'R2', 'tempo_treino_s', 'tempo_pred_s']
    resumo = completas.groupby(['modelo', 'cenario'])[campos].agg(['mean', 'std'])
    resumo.columns = ['_'.join(c) for c in resumo.columns]
    resumo = resumo.reset_index()
    sensibilidade = filtrar(pd.read_csv(pasta / 'sensibilidade_profundidade.csv'))
    return meta, metricas, completas, resumo, sensibilidade


def formatar_numero(valor):
    """Exibe valores muito elevados sem perder sua ordem de grandeza."""
    if abs(valor) >= 1e7:
        return f'{valor:.3e}'
    return f'{valor:,.3f}'.replace(',', '_').replace('.', ',').replace('_', '.')


def mostrar_metricas(meta, metricas, completas, resumo):
    """Apresenta média e desvio padrão dos folds em uma tabela única."""
    print(f'Avaliações incluídas: {len(completas)}/{len(metricas)} registradas.')
    print(f'Folds externos: {meta["folds_externos"]} | Dispositivo: {meta["dispositivo_experimentos"]}')
    tabela = resumo[['modelo', 'cenario']].copy()
    for metrica, rotulo in [('MAE', 'MAE'), ('RMSE', 'RMSE'), ('R2', 'R²')]:
        tabela[f'{rotulo} (média ± DP)'] = [
            f'{formatar_numero(m)} ± {formatar_numero(dp)}'
            for m, dp in zip(resumo[f'{metrica}_mean'], resumo[f'{metrica}_std'])]
    display(tabela)


def grafico_generalizacao(resumo):
    """Compara os modelos em cada cenário disponível."""
    for cenario, dados in resumo.groupby('cenario'):
        dados = dados.sort_values('MAE_mean')
        ax = dados.set_index('modelo')['MAE_mean'].plot.bar(figsize=(9, 4))
        if dados['MAE_mean'].gt(0).all():
            ax.set_yscale('log')
        ax.set(title=f'Generalização para amostras profundas — cenário {cenario}',
               ylabel='MAE médio (escala log, se positiva)', xlabel='Modelo')
        plt.xticks(rotation=30, ha='right'); plt.tight_layout(); plt.show(); plt.close()


def grafico_cenarios(resumo):
    """Preserva a ampliação complementar somente se o modelo discrepante estiver presente."""
    dados = resumo
    titulo = 'Comparação de modelos — escala linear'
    if 'MLP' in dados.modelo.values and dados.modelo.nunique() > 1:
        dados = dados.loc[dados.modelo.ne('MLP')]
        titulo = 'Comparação de modelos — ampliação sem MLP'
    if dados.empty:
        return
    p = dados.pivot(index='modelo', columns='cenario', values='MAE_mean')
    ax = p.plot.bar(figsize=(10, 4))
    ax.set(title=titulo, ylabel='MAE médio', xlabel='Modelo')
    plt.xticks(rotation=30, ha='right'); plt.tight_layout(); plt.show(); plt.close()


def comparar_mudancas(resumo):
    """Compara somente cenários disponíveis frente ao treino superficial."""
    p = resumo.pivot(index='modelo', columns='cenario', values='MAE_mean')
    if 'A' not in p.columns:
        return pd.DataFrame(index=p.index)
    base = p.A.where(p.A.gt(0))
    deltas = pd.DataFrame({f'{c} vs A (%)': 100*(p[c]-base)/base
                          for c in ('B','C') if c in p.columns}, index=p.index).dropna(how='all')
    if not deltas.empty:
        display(deltas.round(3))
        ax = deltas.plot.bar(figsize=(10, 4))
        ax.axhline(0, color='black', linewidth=1)
        ax.set(title='Mudança relativa do MAE — cenários disponíveis',
               ylabel='Variação do MAE (%)', xlabel='Modelo')
        plt.xticks(rotation=30, ha='right'); plt.tight_layout(); plt.show(); plt.close()
    return deltas


def grafico_sensibilidade(sens):
    """Exibe somente as análises de sensibilidade disponíveis."""
    if sens.empty:
        return
    for modelo, dados in sens.groupby('modelo'):
        dados = dados.sort_values(['superior_cm','inferior_cm']).copy()
        dados['intervalo'] = dados.superior_cm.map('{:g}'.format) + '–' + dados.inferior_cm.map('{:g}'.format)
        p = dados.pivot(index=['superior_cm','inferior_cm','intervalo'],
                        columns=['cenario','fold'], values='mediana_prevista').sort_index()
        p.index = p.index.get_level_values('intervalo')
        p.columns = [f'{c} — fold {f}' for c, f in p.columns]
        ax = p.plot(marker='o', figsize=(9, 4))
        ax.set(title=f'{ROTULOS[modelo]} — sensibilidade à profundidade',
               ylabel='Mediana da abundância prevista', xlabel='Intervalo de profundidade (cm)')
        plt.tight_layout(); plt.show(); plt.close()


def mostrar_custo(completas):
    """Resume tempo e memória registrada por cenário, sem estimar picos ausentes."""
    colunas = ['tempo_treino_s','tempo_pred_s','rss_antes_MiB','rss_depois_MiB']
    for cenario, dados in completas.groupby('cenario'):
        custo = dados.groupby('modelo')[colunas].mean()
        display(custo.round(3))
        ax = custo[['tempo_treino_s','tempo_pred_s']].plot.bar(figsize=(9, 4))
        ax.set(title=f'Custo computacional médio — cenário {cenario}', ylabel='Tempo (s)', xlabel='Modelo')
        plt.xticks(rotation=30, ha='right'); plt.tight_layout(); plt.show(); plt.close()


def sintetizar_evidencias(ctx, resumo, deltas, sens):
    """Resume os resultados completos em quatro partes, sem alterar as métricas."""
    ativos, cenarios = selecionados(ctx)
    tradicionais = [m for m in ativos if m in TRADICIONAIS]
    linhas = ['### 10.1. Desempenho dos modelos']
    for cenario, dados in resumo.groupby('cenario'):
        a = dados.set_index('modelo')
        modelos = a.loc[a.index.intersection(tradicionais)]
        linhas.append(f'**Cenário {cenario}:**')
        if not modelos.empty:
            melhor = modelos.MAE_mean.idxmin()
            erro = modelos.loc[melhor, 'MAE_mean']
            linhas.append(f'O melhor modelo tradicional foi {ROTULOS[melhor]}, com MAE médio de {formatar_numero(erro)} nas camadas profundas. Quanto menor esse erro, melhor.')
        if 'TabPFN_v2' in a.index:
            linhas.append(f'O {ROTULOS["TabPFN_v2"]} apresentou MAE médio de {formatar_numero(a.loc["TabPFN_v2", "MAE_mean"])}.')
        if not modelos.empty:
            negativos = int(modelos.R2_mean.lt(0).sum())
            linhas.append(f'{negativos} de {len(modelos)} modelos tradicionais apresentaram R² médio negativo. Um R² negativo indica dificuldade de superar a média dos valores observados no teste pelo critério de erro quadrático.')
    linhas.append('\n### 10.2. Comparação com a referência da mediana')
    for cenario, dados in resumo.groupby('cenario'):
        a = dados.set_index('modelo')
        linhas.append(f'**Cenário {cenario}:**')
        if 'Mediana' not in a.index:
            linhas.append('A referência não possui resultados completos nesta execução.')
            continue
        referencia = a.loc['Mediana', 'MAE_mean']
        linhas.append(f'A mediana do treino, que faz previsões sem usar os preditores, obteve MAE de {formatar_numero(referencia)}.')
        for modelo, dados_modelo in a.drop(index='Mediana').sort_values('MAE_mean').iterrows():
            erro = dados_modelo.MAE_mean
            if referencia > 0:
                ganho = 100*(referencia-erro)/referencia
                if ganho == 0:
                    comparacao = 'igual ao da referência'
                else:
                    percentual = f'{abs(ganho):.2f}'.replace('.', ',')
                    comparacao = f'{percentual}% {"menor" if ganho > 0 else "maior"} que o da referência'
            else:
                comparacao = 'igual ao da referência' if erro == referencia else 'maior que o da referência'
            linhas.append(f'{ROTULOS[modelo]}: MAE de {formatar_numero(erro)}, {comparacao}.')
    linhas.append('\n### 10.3. Avaliação da hipótese')
    a = resumo.loc[resumo.cenario.eq('A')].set_index('modelo')
    if 'A' not in cenarios:
        linhas.append('O treino exclusivamente superficial não foi selecionado; a hipótese principal não pode ser avaliada.')
    elif 'TabPFN_v2' not in ativos or not tradicionais:
        linhas.append('A seleção atual não permite comparar as duas famílias de modelos.')
    elif 'TabPFN_v2' in a.index and set(tradicionais).issubset(a.index):
        tab = a.loc['TabPFN_v2', 'MAE_mean']
        erros = a.loc[tradicionais, 'MAE_mean']
        melhor = erros.idxmin()
        n = int(erros.gt(tab).sum())
        linhas.append(f'O modelo fundacional apresentou MAE de {formatar_numero(tab)}. O melhor modelo tradicional, {ROTULOS[melhor]}, obteve {formatar_numero(erros.loc[melhor])}.')
        linhas.append(f'O modelo fundacional teve erro menor que o de {n} de {len(tradicionais)} modelos tradicionais.')
        if n == len(tradicionais):
            linhas.append('A hipótese foi sustentada de forma descritiva nesta execução.')
        elif n:
            linhas.append('A hipótese recebeu apoio parcial, mas o modelo fundacional não superou todos os tradicionais.')
        else:
            linhas.append('A hipótese não foi sustentada pela métrica principal nesta execução.')
        linhas.append('Essa comparação não comprova superioridade estatística nem permite uma conclusão universal sobre os modelos.')
    else:
        linhas.append('A comparação está incompleta. Consulte as falhas e os metadados da execução.')
    linhas.append('\n### 10.4. Resposta à pergunta de pesquisa')
    if 'A' not in cenarios or a.empty:
        linhas.append('Não há resultados completos do treino exclusivamente superficial para responder à pergunta principal.')
    elif 'Mediana' not in a.index or a.drop(index='Mediana').empty:
        linhas.append('Há resultados do teste profundo, mas a comparação com a referência está incompleta.')
    else:
        referencia = a.loc['Mediana', 'MAE_mean']
        aprendizados = a.drop(index='Mediana')
        n = int(aprendizados.MAE_mean.lt(referencia).sum())
        if n:
            linhas.append(f'Nesta execução, {n} de {len(aprendizados)} modelos de aprendizado de máquina treinados apenas com amostras superficiais reduziram o erro de previsão em camadas profundas de publicações não vistas, em relação à mediana.')
        else:
            linhas.append('Nesta execução, nenhum modelo de aprendizado de máquina treinado apenas com amostras superficiais superou a mediana na previsão das camadas profundas de publicações não vistas.')
        if aprendizados.R2_mean.lt(0).all():
            linhas.append('Todos esses modelos ainda apresentaram R² médio negativo, indicando que a generalização permanece limitada.')
        else:
            linhas.append('Os valores de R² e a variação dos erros entre folds também precisam ser considerados para avaliar a capacidade de generalização.')
    d = deltas.loc[deltas.index.intersection(tradicionais)]
    for col in d:
        v = d[col].dropna()
        if len(v):
            linhas.append(f'Inclusão de amostras profundas ({col}): {int(v.lt(0).sum())} de {len(v)} modelos tradicionais reduziram o MAE médio.')
    for (modelo, cenario), s in sens.groupby(['modelo','cenario']):
        amplitudes = s.groupby('fold').mediana_prevista.agg(lambda x: x.max()-x.min())
        amplitudes = amplitudes.loc[s.groupby('fold').size().ge(2)]
        if not amplitudes.empty:
            n_const = int(np.isclose(amplitudes, 0, rtol=0, atol=1e-9).sum())
            linhas.append(f'Sensibilidade ({ROTULOS[modelo]}, cenário {cenario}): a mediana das previsões não mudou entre os intervalos de profundidade em {n_const} de {len(amplitudes)} folds avaliáveis. Isso não significa que a profundidade seja irrelevante para a abundância real.')
    if 'A' in cenarios and not ctx.get('comparacao_camadas', pd.DataFrame()).empty:
        linhas.append('A comparação entre camadas utiliza os mesmos modelos ajustados. Diferenças nos erros podem refletir a distribuição da abundância e a composição das amostras.')
    linhas.append('\n**Limitações:** unidades de abundância ainda não confirmadas por registro; diferenças entre publicações; recorte operacional de profundidade; poucos dados de propriedades físico-químicas; exclusões de publicações experimentais e não definitivas, quando aplicadas; ausência de teste prospectivo. Os resultados são exploratórios e devem ser discutidos com o professor e o especialista.')
    display(Markdown('  \n'.join(linhas)))


def comparar_publicacoes_pareadas(ctx, resumo):
    """T17 — comparação exploratória por publicação, sem novo ajuste de modelos."""
    from itertools import combinations
    from math import comb

    previsoes = pd.read_csv(ctx['RESULTADOS']/'previsoes.csv')
    chave = ['fold', 'grupo', 'ID']
    linhas = []
    for cenario, modelos in resumo.groupby('cenario'):
        nomes = modelos.modelo.tolist()
        p = previsoes.loc[previsoes.cenario.eq(cenario) & previsoes.modelo.isin(nomes)].copy()
        if p.duplicated(chave+['modelo']).any():
            raise ValueError('Previsões duplicadas na comparação por publicação.')
        if p.groupby(chave)[ctx['ALVO']].nunique().gt(1).any():
            raise ValueError('Alvos observados divergentes para o mesmo registro de teste.')
        p['erro'] = (p[ctx['ALVO']]-p.previsto).abs()
        erros = p.pivot(index=chave, columns='modelo', values='erro')
        if set(erros.columns) != set(nomes) or erros.isna().any().any() or not np.isfinite(erros).all().all():
            raise ValueError('Os modelos completos devem ter os mesmos IDs e erros válidos para comparação.')
        estudos = erros.groupby(level='grupo').mean()
        for a, b in combinations(nomes, 2):
            d = estudos[a]-estudos[b]
            empate = np.isclose(d, 0, rtol=0, atol=1e-12)
            vitorias = int((d.lt(0) & ~empate).sum())
            derrotas = int((d.gt(0) & ~empate).sum())
            n = vitorias+derrotas
            # Teste de sinais condicional à independência dos estudos.
            pvalor = min(1., 2*sum(comb(n,k) for k in range(min(vitorias,derrotas)+1))/2**n) if n else 1.
            retirada = (d.sum()-d)/(len(d)-1) if len(d)>1 else pd.Series(dtype=float)
            linhas.append({'cenario':cenario, 'modelo A':a, 'modelo B':b,
                           'publicações':len(d), 'A menor':vitorias, 'empates':int(empate.sum()),
                           'B menor':derrotas, 'delta médio A-B':d.mean(), 'delta mediano A-B':d.median(),
                           'delta sem 1 estudo (mín.)':retirada.min(), 'delta sem 1 estudo (máx.)':retirada.max(),
                           'p condicional':pvalor})
    tabela = pd.DataFrame(linhas)
    if tabela.empty:
        print('T17 — Sem pares completos para comparação por publicação.')
        return tabela
    # Holm dentro de cada cenário; não torna independentes os estudos ou os folds.
    for _, g in tabela.groupby('cenario'):
        p = g['p condicional'].sort_values()
        tabela.loc[p.index, 'p Holm condicional'] = np.minimum(1, np.maximum.accumulate(p.to_numpy()*np.arange(len(p),0,-1)))
    display(Markdown('**T17 — Diferenças por publicação (A − B):** valores negativos favorecem A. '
                     'A faixa sem um estudo retira cada publicação apenas da agregação, sem retreinar. '
                     'Os valores p são diagnósticos condicionais, não evidência confirmatória, '
                     'pois a independência das publicações e dos ajustes não foi demonstrada.'))
    display(tabela.round(4))
    return tabela


def mostrar_manuscrito(ctx, meta, completas, resumo):
    """T21 e T23 — síntese em inglês a partir dos resultados exportados."""
    a = resumo.loc[resumo.cenario.eq('A')].sort_values('MAE_mean')
    if a.empty:
        display(Markdown('**Abstract and results:** No complete results are available for the main shallow-training scenario.'))
        return
    tabela = a[['modelo','MAE_mean','MAE_std','RMSE_mean','RMSE_std','R2_mean','R2_std']].copy()
    por_estudo = pd.read_csv(ctx['RESULTADOS']/'mae_global_por_estudo.csv')
    tabela = tabela.merge(por_estudo.loc[por_estudo.cenario.eq('A'), ['modelo','mean']], on='modelo', how='left', validate='one_to_one')
    tabela = tabela.rename(columns={'modelo':'Model', 'MAE_mean':'MAE mean', 'MAE_std':'MAE SD',
        'RMSE_mean':'RMSE mean', 'RMSE_std':'RMSE SD', 'R2_mean':'R² mean', 'R2_std':'R² SD', 'mean':'Study-weighted MAE'})
    tabela['Model'] = tabela['Model'].map(ROTULOS)
    base = pd.read_csv(ctx['RESULTADOS']/'base_analitica_ids.csv')
    treino = int(base.camada.eq('Superficial').sum()); teste = int(base.camada.eq('Profunda').sum())
    n = len(completas.loc[completas.cenario.eq('A')])
    melhor = a.iloc[0]
    baseline = a.loc[a.modelo.eq('Mediana'), 'MAE_mean']
    resultados = f'{n} complete model-fold evaluations were included in scenario A. {ROTULOS[melhor.modelo]} had the lowest mean deep-test MAE ({melhor.MAE_mean:,.2f}).'
    if len(baseline) and baseline.iloc[0]>0 and melhor.modelo!='Mediana':
        resultados += f' This was {100*(1-melhor.MAE_mean/baseline.iloc[0]):.2f}% below the training-median reference.'
    fund = a.loc[a.modelo.eq('TabPFN_v2'), 'MAE_mean']
    trad = a.loc[a.modelo.isin(TRADICIONAIS), 'MAE_mean']
    if len(fund) and len(trad):
        resultados += f' The foundation model had an MAE of {fund.iloc[0]:,.2f}; it outperformed {int(trad.gt(fund.iloc[0]).sum())} of {len(trad)} traditional models on this metric.'
    else:
        resultados += ' The comparison between model families is incomplete.'
    if tabela['Study-weighted MAE'].notna().any():
        p = tabela.loc[tabela['Study-weighted MAE'].idxmin()]
        resultados += f' With equal weight per publication, {p["Model"]} had the lowest MAE ({p["Study-weighted MAE"]:,.2f}).'
    if a.R2_mean.lt(0).all():
        resultados += ' All complete models had negative mean R².'
    display(Markdown('**Abstract (draft).** This study evaluates whether shallow soil observations can predict corrected microplastic abundance '
                     'in deep layers of unseen publications. '
                     f'The analytical dataset contains {len(base):,} records ({treino:,} shallow and {teste:,} deep). '
                     f'We used publication-grouped validation with {meta["folds_externos"]} outer folds and {meta["folds_internos"]} inner folds for tuning the traditional models. '
                     + resultados + ' The findings are exploratory because units, campaign independence and post-hoc study selection limit interpretation. '
                     'Independent validation is needed before using the predictions for monitoring.\n\n'
                     '**Results.** '+resultados+' The table reports fold means and sample standard deviations; '
                     'study-weighted MAE is complementary to the primary fold-average MAE.'))
    display(tabela.round(3))
    display(Markdown('**Data and code availability (draft).** The source dataset is archived at '
                     '[Zenodo](https://doi.org/10.5281/zenodo.20806151) under CC BY 4.0. '
                     'The project repository contains the analysis code, configuration, recorded checksum, folds, predictions and metrics. '
                     'The code license and a project archive DOI must be confirmed before submission.'))
