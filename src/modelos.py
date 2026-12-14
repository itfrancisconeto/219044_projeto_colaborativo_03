"""Modelos, validação e interpretação (seções 14–15 e 17)."""
import json, gc
from contextlib import nullcontext
from html import escape
import warnings
from time import perf_counter
from importlib.metadata import version
import pandas as pd
import numpy as np
import psutil
from IPython.display import display, HTML
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.dummy import DummyRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from .config import configuracao_modelos

class EnsembleTradicional(RegressorMixin, BaseEstimator):
    """Ajusta modelos independentes em blocos disjuntos e agrega previsões."""

    def __init__(self, estimador, max_registros=500, seed=42):
        self.estimador = estimador
        self.max_registros = max_registros
        self.seed = seed

    def fit(self, X, y):
        if self.max_registros < 1 or not len(X):
            raise ValueError('Tamanho de bloco ou treino inválido.')

        rng = np.random.default_rng(self.seed)
        n = (len(X) + self.max_registros - 1) // self.max_registros
        blocos = np.array_split(rng.permutation(len(X)), n)

        self.modelos_ = []
        self.tamanhos_blocos_ = [len(b) for b in blocos]

        for bloco in blocos:
            modelo = clone(self.estimador)
            modelo.fit(X.iloc[bloco], y.iloc[bloco])
            self.modelos_.append(modelo)

        return self

    def predict(self, X):
        soma = np.zeros(len(X), dtype=float)

        for modelo in self.modelos_:
            pred = modelo.predict(X)

            if pred.shape != soma.shape or not np.isfinite(pred).all():
                raise ValueError('Previsões inválidas em um bloco tradicional.')

            soma += pred

        return soma / len(self.modelos_)


def preparar_modelos(ctx):
    """14. Pré-processamento e modelos."""
    # Dependências explícitas das etapas anteriores.
    CAT = ctx['CAT']
    NUM = ctx['NUM']
    configuracao = configuracao_modelos(ctx)
    TABPFN_THREADS = ctx['TABPFN_THREADS']

    class CatBoostCompativel(RegressorMixin, BaseEstimator):
        """Adaptador de API sklearn; preserva o algoritmo CatBoost e seus parâmetros."""
        def __init__(self, depth=configuracao['CatBoost']['depth_inicial']):
            self.depth = depth

        def fit(self, X, y):
            """Ajusta CatBoost usando os parâmetros fixos do experimento."""
            self.modelo_ = CatBoostRegressor(
                **configuracao['CatBoost']['parametros'],
                depth=self.depth
            )
            self.modelo_.fit(X, y)
            self.n_features_in_ = X.shape[1]
            return self

        def predict(self, X):
            """Retorna as previsões do CatBoost ajustado."""
            return self.modelo_.predict(X)

    def pre_processador():
        """Cria transformações independentes, ajustadas apenas no treino."""
        pre = configuracao['pre_processamento']
        numerico = Pipeline([('imputar', SimpleImputer(**pre['imputacao_numerica'])),
                            ('escalar', StandardScaler())])
        categorico = Pipeline([('imputar', SimpleImputer(**pre['imputacao_categorica'])),
                                ('codificar', OneHotEncoder(**pre['codificacao']))])
        return ColumnTransformer([('num',numerico,NUM), ('cat',categorico,CAT)])


    def inversa_log(z):
        """Retorna abundância não negativa na escala original."""
        return np.maximum(0, np.expm1(z))


    def pipeline(modelo):
        """Agrupa pré-processamento, regressão e transformação opcional do alvo."""
        reg = TransformedTargetRegressor(
            regressor=modelo,
            func=np.log1p if ctx['USAR_LOG_ALVO'] else lambda y: y,
            inverse_func=inversa_log if ctx['USAR_LOG_ALVO'] else lambda y: np.maximum(0, y),
            **configuracao['pre_processamento']['transformacao_alvo']
        )
        return Pipeline([('pre',pre_processador()), ('reg',reg)])


    def modelos_tradicionais():
        """Retorna cinco regressores e duas configurações por busca."""
        return {
            'RF': (RandomForestRegressor(**configuracao['RF']['parametros']), configuracao['RF']['grade']),
            'XGBoost': (XGBRegressor(**configuracao['XGBoost']['parametros']), configuracao['XGBoost']['grade']),
            'LightGBM': (LGBMRegressor(**configuracao['LightGBM']['parametros']), configuracao['LightGBM']['grade']),
            'CatBoost': (CatBoostCompativel(), configuracao['CatBoost']['grade']),
            'MLP': (MLPRegressor(**configuracao['MLP']['parametros']), configuracao['MLP']['grade'])}


    def criar_tabpfn():
        """Inicializa TabPFN v2 na CPU com economia de memória."""
        import torch
        from tabpfn import TabPFNRegressor

        versao_tabpfn = configuracao['TabPFN_v2']['versao']
        if version('tabpfn') != versao_tabpfn:
            raise RuntimeError(
                f'Instale tabpfn=={versao_tabpfn} para reproduzir a versão v2 deste experimento.'
            )

        # Limita o paralelismo do PyTorch.
        torch.set_num_threads(TABPFN_THREADS)

        return TabPFNRegressor(**configuracao['TabPFN_v2']['parametros'])

    nomes = ['Mediana']+list(modelos_tradicionais())+(['TabPFN_v2'] if ctx['EXECUTAR_TABPFN'] else [])
    print('Modelos:', [nome for nome in nomes if ctx['MODELOS_ATIVOS'][nome]])

    ctx.update({
        'criar_tabpfn': criar_tabpfn,
        'modelos_tradicionais': modelos_tradicionais,
        'pipeline': pipeline,
    })
    return ctx


def prever_tabpfn_blocos(ctx, treino, teste, fold, progresso=None, teste_superficial=None):
    """Combina previsões dos mesmos blocos; se solicitado, retorna também previsão e tempo superficiais."""
    X, Y = ctx['X'], ctx['Y']
    max_registros = ctx['TABPFN_MAX_REGISTROS']
    lote = ctx['TABPFN_LOTE']
    if max_registros < 1 or lote < 1 or not len(treino) or not len(teste):
        raise ValueError('Contexto, lote ou conjunto de registros inválido.')
    if ctx['TABPFN_AGREGACAO'] != 'mean':
        raise ValueError('Agregação TabPFN não suportada.')
    rng = np.random.default_rng(ctx['SEED'] + fold)
    n_blocos = (len(treino) + max_registros - 1) // max_registros
    blocos = np.array_split(rng.permutation(treino), n_blocos)
    soma = np.zeros(len(teste), dtype=float)
    tempo_treino = tempo_pred = tempo_superficial = 0.
    soma_superficial = np.zeros(0 if teste_superficial is None else len(teste_superficial), dtype=float)

    for i, bloco in enumerate(blocos):
        if progresso is not None:
            progresso(i, n_blocos)
        model = None
        try:
            t = perf_counter()
            model = ctx['pipeline'](ctx['criar_tabpfn']())
            model.fit(X.iloc[bloco], Y.iloc[bloco])
            tempo_treino += perf_counter() - t

            t = perf_counter()
            pred = np.concatenate([
                model.predict(X.iloc[teste[i:i + lote]])
                for i in range(0, len(teste), lote)
            ])
            if pred.shape != soma.shape or not np.isfinite(pred).all():
                raise ValueError('Previsões inválidas em um bloco do TabPFN.')
            soma += pred
            tempo_pred += perf_counter() - t
            # Mantém os lotes profundos originais e reutiliza o bloco já ajustado.
            if soma_superficial.size:
                t = perf_counter()
                pred_superficial = np.concatenate([
                    model.predict(X.iloc[teste_superficial[j:j + lote]])
                    for j in range(0, len(teste_superficial), lote)
                ])
                if pred_superficial.shape != soma_superficial.shape or not np.isfinite(pred_superficial).all():
                    raise ValueError('Previsões superficiais inválidas em um bloco.')
                soma_superficial += pred_superficial
                tempo_superficial += perf_counter() - t
        finally:
            del model
            gc.collect()
        if progresso is not None:
            progresso(i+1, n_blocos)

    resultado = (soma / n_blocos, [len(b) for b in blocos], tempo_treino, tempo_pred)
    if teste_superficial is not None:
        return (*resultado, soma_superficial / n_blocos, tempo_superficial)
    return resultado


def treinar(ctx, progresso=False):
    """15. Treinamento e avaliação externa."""
    # Dependências explícitas das etapas anteriores.
    ALVO = ctx['ALVO']
    EXECUTAR_TABPFN = ctx['EXECUTAR_TABPFN']
    G = ctx['G']
    K_INTERNO = ctx['K_INTERNO']
    RESULTADOS = ctx['RESULTADOS']
    X = ctx['X']
    Y = ctx['Y']
    base = ctx['base']
    modelos_tradicionais = ctx['modelos_tradicionais']
    pipeline = ctx['pipeline']
    splits = ctx['splits']
    configuracao = configuracao_modelos(ctx)
    TABPFN_THREADS = ctx['TABPFN_THREADS']
    TABPFN_LOTE = ctx['TABPFN_LOTE']

    # Atividade do professor — pp. 11–14 e 20

    def avaliar(y, pred, grupos):
        """Calcula erros na escala original e MAE com peso igual por publicação."""
        err = pd.DataFrame({'erro':np.abs(np.asarray(y)-pred), 'grupo':np.asarray(grupos)})
        return {'MAE':mean_absolute_error(y,pred), 'RMSE':np.sqrt(mean_squared_error(y,pred)),
                'R2':r2_score(y,pred), 'MAE_estudo':err.groupby('grupo').erro.mean().mean()}


    def ajustar_modelo(nome, treino, fold):
        """Busca hiperparâmetros no treino por grupos e retorna modelo ajustado."""
        if nome == 'Mediana':
            model = DummyRegressor(**configuracao['Mediana']['parametros']).fit(X.iloc[treino], Y.iloc[treino])
            return model, {}, 1, np.nan

        estimador, grade = modelos_tradicionais()[nome]
        grade = {'reg__regressor__'+k:v for k,v in grade.items()}

        modelo = pipeline(estimador)
        usar_blocos = ctx['USAR_BLOCOS_MODELOS_TRADICIONAIS']
        cv = GroupKFold(K_INTERNO)

        if usar_blocos:
            max_registros = ctx['TRADICIONAIS_MAX_REGISTROS']
            modelo = EnsembleTradicional(
                modelo, max_registros, ctx['SEED'] + fold
            )
            grade = {'estimador__'+k:v for k,v in grade.items()}

        busca = GridSearchCV(
            modelo, grade, cv=cv,
            **configuracao['GridSearchCV']
        )

        busca.fit(
            X.iloc[treino],
            Y.iloc[treino],
            groups=G.iloc[treino]
        )

        melhor = busca.best_estimator_
        params = busca.best_params_.copy()
        n_candidatos = len(busca.cv_results_['params'])
        n_ajustes = n_candidatos*K_INTERNO+1

        if usar_blocos:
            tamanhos = melhor.tamanhos_blocos_

            n_blocos_cv = sum(
                (len(t)+max_registros-1)//max_registros
                for t, _ in cv.split(
                    X.iloc[treino], Y.iloc[treino], G.iloc[treino]
                )
            )

            n_ajustes = n_candidatos*n_blocos_cv + len(tamanhos)

            params.update(
                n_blocos=len(tamanhos),
                tamanhos_blocos=tamanhos,
                max_registros_por_bloco=max_registros,
                agregacao='mean',
                seed_blocos=ctx['SEED']+fold
            )

        return melhor, params, n_ajustes, -busca.best_score_


    def executar_ajuste(fold, cenario, nome, treino, teste, progresso_blocos=None):
        """Treina e avalia uma combinação, guardando tempo, memória e previsões."""
        rss = psutil.Process().memory_info().rss/2**20
        teste_superficial = (ctx.get('testes_superficiais', {}).get(fold, np.array([], dtype=int))
                             if cenario == 'A' else np.array([], dtype=int))
        pred_superficial, tempo_superficial = np.array([]), 0.
        if nome == 'TabPFN_v2':
            pred, tamanhos, tempo_treino, tempo_pred, pred_superficial, tempo_superficial = prever_tabpfn_blocos(
                ctx, treino, teste, fold, progresso=progresso_blocos, teste_superficial=teste_superficial)
            model = None
            n_ajustes, mae_cv = len(tamanhos), np.nan
            tabpfn = configuracao['TabPFN_v2']['parametros']
            params = {
                'n_estimators': tabpfn['n_estimators'],
                'fine_tuning': configuracao['TabPFN_v2']['fine_tuning'],
                'device': tabpfn['device'],
                'ignore_pretraining_limits': tabpfn['ignore_pretraining_limits'],
                'fit_mode': tabpfn['fit_mode'],
                'memory_saving_mode': tabpfn['memory_saving_mode'],
                'n_jobs': tabpfn['n_jobs'],
                'threads': TABPFN_THREADS,
                'lote_predicao': TABPFN_LOTE,
                'max_registros_por_bloco': ctx['TABPFN_MAX_REGISTROS'],
                'agregacao': ctx['TABPFN_AGREGACAO'],
                'n_blocos': n_ajustes,
                'tamanhos_blocos': tamanhos,
                'seed_blocos': ctx['SEED'] + fold
            }
        else:
            t = perf_counter()
            model, params, n_ajustes, mae_cv = ajustar_modelo(nome, treino, fold)
            tempo_treino = perf_counter() - t
            t = perf_counter()
            pred = model.predict(X.iloc[teste])
            tempo_pred = perf_counter() - t
            if len(teste_superficial):
                t = perf_counter()
                pred_superficial = model.predict(X.iloc[teste_superficial])
                tempo_superficial = perf_counter() - t

        assert np.isfinite(pred).all()
        info = {'fold':fold, 'cenario':cenario, 'modelo':nome,'n_treino':len(treino),'n_teste':len(teste),
                'ajustes':n_ajustes, 'MAE_cv_interno':mae_cv, 'tempo_treino_s':tempo_treino,'tempo_pred_s':tempo_pred,
                'rss_antes_MiB':rss,'rss_depois_MiB':psutil.Process().memory_info().rss/2**20,
                'parametros':json.dumps(params,ensure_ascii=False)}
        info.update(avaliar(Y.iloc[teste],pred,G.iloc[teste]))
        previsao = base.iloc[teste][['ID','grupo',ALVO]].assign(fold=fold,cenario=cenario,modelo=nome,previsto=pred)
        info_superficial, previsao_superficial = None, None
        if len(teste_superficial):
            assert len(pred_superficial) == len(teste_superficial) and np.isfinite(pred_superficial).all()
            info_superficial = {'fold':fold, 'cenario':cenario, 'modelo':nome,
                                'n_teste':len(teste_superficial), 'tempo_pred_s':tempo_superficial}
            y, grupos = Y.iloc[teste_superficial], G.iloc[teste_superficial]
            if len(y) >= 2:
                info_superficial.update(avaliar(y, pred_superficial, grupos))
            else:
                erro = mean_absolute_error(y, pred_superficial)
                info_superficial.update(MAE=erro, RMSE=erro, R2=np.nan, MAE_estudo=erro)
            previsao_superficial = base.iloc[teste_superficial][['ID','grupo',ALVO]].assign(
                fold=fold, cenario=cenario, modelo=nome, previsto=pred_superficial)
        return model, info, previsao, info_superficial, previsao_superficial


    def rodar_experimentos():
        """Executa cenários e mantém registro de erros, sem fabricar resultados."""
        metricas, previsoes, falhas_modelo, interpretaveis = [], [], [], {}
        metricas_superficiais, previsoes_superficiais = [], []
        colunas_metricas = ['fold','cenario','modelo','n_teste','tempo_pred_s','MAE','RMSE','R2','MAE_estudo']
        colunas_previsoes = ['ID','grupo',ALVO,'fold','cenario','modelo','previsto']
        def salvar_superficiais():
            m = pd.DataFrame(metricas_superficiais, columns=colunas_metricas)
            p = (pd.concat(previsoes_superficiais, ignore_index=True) if previsoes_superficiais
                 else pd.DataFrame(columns=colunas_previsoes))
            m.to_csv(RESULTADOS/'metricas_superficiais.csv', index=False)
            p.to_csv(RESULTADOS/'previsoes_superficiais.csv', index=False)
            return m, p
        salvar_superficiais()
        nomes = ['Mediana']+list(modelos_tradicionais())+(['TabPFN_v2'] if EXECUTAR_TABPFN else [])
        nomes = [nome for nome in nomes if ctx['MODELOS_ATIVOS'][nome]]

        if not nomes:
            raise ValueError('Nenhum modelo habilitado em MODELOS_ATIVOS.')
        total = len(splits)
        estado = {nome: {'ok':0, 'falhas':0, 'mae':None, 'avisos':set(), 'erro':None}
                  for nome in nomes}
        painel = None

        def atualizar(ativo=None, fold=None, cenario=None, blocos=None):
            nonlocal painel
            if not progresso:
                return
            feitos = sum(e['ok']+e['falhas'] for e in estado.values())
            falhas = sum(e['falhas'] for e in estado.values())
            def barra(n, maximo):
                return f'<progress value="{n}" max="{max(1,maximo)}" style="width:100%"></progress>'
            titulo = f'Fold {fold} — Cenário {cenario}' if ativo else 'Progresso dos experimentos'
            linhas = [f'<b>{escape(titulo)}</b>',
                      f'<p>Geral: {feitos}/{total*len(nomes)} avaliações processadas · {falhas} falhas</p>',
                      barra(feitos,total*len(nomes))]
            for nome, e in estado.items():
                n = e['ok']+e['falhas']
                status = 'Em execução' if ativo == nome else ('Finalizado' if n == total else 'Aguardando')
                mae = '' if e['mae'] is None else f' · Último MAE: {e["mae"]:.2f}'
                linhas += [f'<p style="margin-bottom:0"><b>{escape(nome)}</b> — {status} · {e["ok"]}/{total} concluídas · {e["falhas"]} falhas{mae}</p>', barra(n,total)]
                if ativo == nome and blocos is not None:
                    feitos_b, total_b = blocos
                    linhas += [f'<div>Blocos TabPFN concluídos: {feitos_b}/{total_b}</div>', barra(feitos_b,total_b)]
                if e['erro'] is not None:
                    linhas.append(f'<div>Última falha: {escape(e["erro"])}</div>')
                if e['avisos']:
                    msgs = ''.join(f'<li>{escape(msg)}</li>' for msg in sorted(e['avisos']))
                    linhas.append(f'<details><summary>{len(e["avisos"])} aviso(s) distinto(s)</summary><ul>{msgs}</ul></details>')
            html = HTML('<div style="max-width:850px">'+''.join(linhas)+'</div>')
            if painel is None:
                painel = display(html, display_id=True)
            else:
                painel.update(html)

        atualizar()
        for fold, cenario, treino, teste in splits:
            for nome in nomes:
                atualizar(nome, fold, cenario)
                e = estado[nome]
                callback = (lambda feitos, total_b: atualizar(nome, fold, cenario, (feitos, total_b))) if progresso else None
                with (warnings.catch_warnings(record=True) if progresso else nullcontext([])) as avisos:
                    try:
                        model, info, pred, info_sup, pred_sup = executar_ajuste(fold,cenario,nome,treino,teste,callback)
                        metricas.append(info); previsoes.append(pred)
                        if info_sup is not None:
                            metricas_superficiais.append(info_sup); previsoes_superficiais.append(pred_sup)
                        if nome == 'RF' and cenario in ['A','B']:
                            interpretaveis[(fold,cenario,nome)] = (model,treino,teste)
                        e['ok'] += 1
                        e['mae'] = info['MAE']
                        if not progresso:
                            print(f'{fold} {cenario} {nome}: MAE={info["MAE"]:.2f}', flush=True)
                        del model; gc.collect()
                    except Exception as erro:
                        falhas_modelo.append({'fold':fold,'cenario':cenario,'modelo':nome,'erro':str(erro)})
                        e['falhas'] += 1
                        e['erro'] = str(erro)
                        if not progresso:
                            print(f'{fold} {cenario} {nome}: FALHA — {erro}',flush=True)
                e['avisos'].update(f'{a.category.__name__}: {a.message} ({a.filename}:{a.lineno})' for a in avisos)
                atualizar()
                pd.DataFrame(metricas).to_csv(RESULTADOS/'metricas_folds.csv',index=False)
                if previsoes: pd.concat(previsoes,ignore_index=True).to_csv(RESULTADOS/'previsoes.csv',index=False)
                pd.DataFrame(falhas_modelo,columns=['fold','cenario','modelo','erro']).to_csv(RESULTADOS/'falhas.csv',index=False)
                salvar_superficiais()
        if not metricas: raise RuntimeError('Nenhum modelo executado; consulte falhas.csv.')
        m_sup, p_sup = salvar_superficiais()
        return pd.DataFrame(metricas),pd.concat(previsoes,ignore_index=True),pd.DataFrame(falhas_modelo),interpretaveis,m_sup,p_sup

    metricas, previsoes, falhas_modelo, interpretaveis, m_sup, p_sup = rodar_experimentos()

    ctx.update({
        'executar_ajuste': executar_ajuste,
        'falhas_modelo': falhas_modelo,
        'interpretaveis': interpretaveis,
        'metricas': metricas,
        'previsoes': previsoes,
        'metricas_superficiais': m_sup,
        'previsoes_superficiais': p_sup,
    })
    return ctx


def interpretar(ctx):
    """17. Interpretabilidade e sensibilidade."""
    # Dependências explícitas das etapas anteriores.
    CAT = ctx['CAT']
    NUM = ctx['NUM']
    RESULTADOS = ctx['RESULTADOS']
    SEED = ctx['SEED']
    X = ctx['X']
    Y = ctx['Y']
    inf = ctx['inf']
    interpretaveis = ctx['interpretaveis']
    sup = ctx['sup']

    # Atividade do professor — p. 15

    def importancia_agrupada(model, teste, fold, cenario):
        """Permuta atributos em blocos coerentes, calculando aumento do MAE."""
        xt, yt = X.iloc[teste].copy(), Y.iloc[teste]
        ref = mean_absolute_error(yt, model.predict(xt))
        blocos = {'profundidade':NUM[:2], 'faixa_tamanho':NUM[2:4],
          'localizacao':NUM[4:], **{c:[c] for c in CAT}}
        rng = np.random.default_rng(SEED+fold)
        linhas = []
        for nome, cols in blocos.items():
            for repeticao in range(3):
                xp = xt.copy(); xp[cols] = xt[cols].iloc[rng.permutation(len(xt))].to_numpy()
                linhas.append({'fold':fold,'cenario':cenario,'modelo':'RF','atributo':nome,
                               'repeticao':repeticao+1,'delta_MAE':mean_absolute_error(yt,model.predict(xp))-ref})
        return linhas


    def sensibilidade_profundidade(model, teste, fold, cenario):
        """Varia limites em intervalos profundos observados fora das publicações de teste."""
        base = ctx['base']
        livre = ~ctx['G'].isin(ctx['G'].iloc[teste])
        elegiveis = base.index[livre & base.camada.eq('Profunda')]
        observados = set(map(tuple, X.iloc[elegiveis][NUM[:2]].drop_duplicates().to_numpy()))
        linhas = []
        for u,l in [(20,30),(30,40)]:
            if (u,l) not in observados: continue
            xp = X.iloc[teste].copy(); xp[sup],xp[inf] = u,l
            linhas.append({'fold':fold,'cenario':cenario,'modelo':'RF','superior_cm':u,'inferior_cm':l,
                           'n':len(xp),'mediana_prevista':float(np.median(model.predict(xp)))})
        return linhas

    imp, sens = [], []
    for (fold,cenario,nome),(model,treino,teste) in interpretaveis.items():
        imp.extend(importancia_agrupada(model,teste,fold,cenario))
        sens.extend(sensibilidade_profundidade(model,teste,fold,cenario))
    imp = pd.DataFrame(imp, columns=[
        'fold', 'cenario', 'modelo', 'atributo',
        'repeticao', 'delta_MAE'
    ])

    sens = pd.DataFrame(sens, columns=[
        'fold', 'cenario', 'modelo', 'superior_cm',
        'inferior_cm', 'n', 'mediana_prevista'
    ])
    imp.to_csv(RESULTADOS/'importancia_permutacao.csv',index=False)
    sens.to_csv(RESULTADOS/'sensibilidade_profundidade.csv',index=False)
    if not imp.empty: display(imp.groupby(['cenario','atributo']).delta_MAE.mean().unstack(0).round(2))
    if not sens.empty: display(sens)

    ctx.update({
        'imp': imp,
        'sens': sens,
    })
    return ctx
