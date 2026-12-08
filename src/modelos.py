"""Modelos, validação e interpretação (seções 14–15 e 17)."""
import json, gc
from time import perf_counter
from importlib.metadata import version
import pandas as pd
import numpy as np
import psutil
from IPython.display import display
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.dummy import DummyRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor


def preparar_modelos(ctx):
    """14. Pré-processamento e modelos."""
    # Dependências explícitas das etapas anteriores.
    CAT = ctx['CAT']
    NUM = ctx['NUM']
    N_JOBS = ctx['N_JOBS']
    SEED = ctx['SEED']
    TABPFN_ESTIMADORES = ctx['TABPFN_ESTIMADORES']
    TABPFN_THREADS = ctx['TABPFN_THREADS']

    class CatBoostCompativel(RegressorMixin, BaseEstimator):
        """Adaptador de API sklearn; preserva o algoritmo CatBoost e seus parâmetros."""
        def __init__(self, depth=4):
            self.depth = depth

        def fit(self, X, y):
            """Ajusta CatBoost usando os parâmetros fixos do experimento."""
            self.modelo_ = CatBoostRegressor(iterations=100, learning_rate=.08,
                random_seed=SEED, thread_count=N_JOBS, verbose=False,
                allow_writing_files=False, depth=self.depth)
            self.modelo_.fit(X, y)
            self.n_features_in_ = X.shape[1]
            return self

        def predict(self, X):
            """Retorna as previsões do CatBoost ajustado."""
            return self.modelo_.predict(X)


    def pre_processador():
        """Cria transformações independentes, ajustadas apenas no treino."""
        numerico = Pipeline([('imputar', SimpleImputer(strategy='median', keep_empty_features=True)),
                             ('escalar', StandardScaler())])
        categorico = Pipeline([('imputar', SimpleImputer(strategy='constant', fill_value='__AUSENTE__')),
                                ('codificar', OneHotEncoder(handle_unknown='ignore', sparse_output=False,
                                                           min_frequency=5))])
        return ColumnTransformer([('num',numerico,NUM), ('cat',categorico,CAT)])


    def inversa_log(z):
        """Retorna abundância não negativa na escala original."""
        return np.maximum(0, np.expm1(z))


    def pipeline(modelo):
        """Agrupa pré-processamento, regressão e inversão do alvo."""
        reg = TransformedTargetRegressor(regressor=modelo, func=np.log1p,
                                        inverse_func=inversa_log, check_inverse=False)
        return Pipeline([('pre',pre_processador()), ('reg',reg)])


    def modelos_tradicionais():
        """Retorna cinco regressores e duas configurações por busca."""
        return {
            'RF': (RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=N_JOBS), {'min_samples_leaf':[2,8]}),
            'XGBoost': (XGBRegressor(n_estimators=100, learning_rate=.08, random_state=SEED, n_jobs=N_JOBS), {'max_depth':[3,6]}),
            'LightGBM': (LGBMRegressor(n_estimators=100, learning_rate=.08, random_state=SEED, n_jobs=N_JOBS, verbosity=-1), {'num_leaves':[15,31]}),
            'CatBoost': (CatBoostCompativel(), {'depth':[4,6]}),
            'MLP': (MLPRegressor(max_iter=250, random_state=SEED, early_stopping=False), {'hidden_layer_sizes':[(32,), (64,32)]})}


    def criar_tabpfn():
        """Inicializa TabPFN v2 na CPU com economia de memória."""
        import torch
        from tabpfn import TabPFNRegressor

        if version('tabpfn') != '2.0.9':
            raise RuntimeError(
                'Instale tabpfn==2.0.9 para reproduzir a versão v2 deste experimento.'
            )

        # Limita o paralelismo do PyTorch.
        torch.set_num_threads(TABPFN_THREADS)

        return TabPFNRegressor(
            device='cpu',
            n_estimators=TABPFN_ESTIMADORES,
            random_state=SEED,
            ignore_pretraining_limits=False,
            fit_mode='low_memory',
            memory_saving_mode=True,
            n_jobs=1
        )

    print('Modelos:', list(modelos_tradicionais()), '+ TabPFN v2 + mediana')

    ctx.update({
        'criar_tabpfn': criar_tabpfn,
        'modelos_tradicionais': modelos_tradicionais,
        'pipeline': pipeline,
    })
    return ctx


def treinar(ctx):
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
    criar_tabpfn = ctx['criar_tabpfn']
    modelos_tradicionais = ctx['modelos_tradicionais']
    pipeline = ctx['pipeline']
    splits = ctx['splits']
    TABPFN_ESTIMADORES = ctx['TABPFN_ESTIMADORES']
    TABPFN_THREADS = ctx['TABPFN_THREADS']
    TABPFN_LOTE = ctx['TABPFN_LOTE']

    # Atividade do professor — pp. 11–14 e 20

    def avaliar(y, pred, grupos):
        """Calcula erros na escala original e MAE com peso igual por publicação."""
        err = pd.DataFrame({'erro':np.abs(np.asarray(y)-pred), 'grupo':np.asarray(grupos)})
        return {'MAE':mean_absolute_error(y,pred), 'RMSE':np.sqrt(mean_squared_error(y,pred)),
                'R2':r2_score(y,pred), 'MAE_estudo':err.groupby('grupo').erro.mean().mean()}


    def ajustar_modelo(nome, treino):
        """Busca hiperparâmetros no treino por grupos e retorna modelo ajustado."""
        if nome == 'Mediana':
            model = DummyRegressor(strategy='median').fit(X.iloc[treino], Y.iloc[treino])
            return model, {}, 1, np.nan
        if nome == 'TabPFN_v2':

            model = pipeline(criar_tabpfn()).fit(
                X.iloc[treino], Y.iloc[treino]
            )

            params = {
                'n_estimators': TABPFN_ESTIMADORES,
                'fine_tuning': False,
                'device': 'cpu',
                'ignore_pretraining_limits': False,
                'fit_mode': 'low_memory',
                'memory_saving_mode': True,
                'n_jobs': 1,
                'threads': TABPFN_THREADS,
                'lote_predicao': TABPFN_LOTE
            }

            return model, params, 1, np.nan
        estimador, grade = modelos_tradicionais()[nome]
        grade = {'reg__regressor__'+k:v for k,v in grade.items()}
        busca = GridSearchCV(pipeline(estimador), grade, cv=GroupKFold(K_INTERNO),
                             scoring='neg_mean_absolute_error', n_jobs=1, error_score='raise')
        busca.fit(X.iloc[treino], Y.iloc[treino], groups=G.iloc[treino])
        return busca.best_estimator_, busca.best_params_, len(busca.cv_results_['params'])*K_INTERNO+1, -busca.best_score_


    def executar_ajuste(fold, cenario, nome, treino, teste):
        """Treina e avalia uma combinação, guardando tempo, memória e previsões."""
        rss = psutil.Process().memory_info().rss/2**20
        t = perf_counter()
        model, params, n_ajustes, mae_cv = ajustar_modelo(nome, treino)
        tempo_treino = perf_counter()-t
        t = perf_counter()

        if nome == 'TabPFN_v2':

            # Processa pequenos lotes para reduzir o uso de RAM.
            pred = np.concatenate([
                model.predict(X.iloc[teste[i:i + TABPFN_LOTE]])
                for i in range(0, len(teste), TABPFN_LOTE)
            ])

        else:

            pred = model.predict(X.iloc[teste])

        tempo_pred = perf_counter() - t
        assert np.isfinite(pred).all()
        info = {'fold':fold, 'cenario':cenario, 'modelo':nome,'n_treino':len(treino),'n_teste':len(teste),
                'ajustes':n_ajustes, 'MAE_cv_interno':mae_cv, 'tempo_treino_s':tempo_treino,'tempo_pred_s':tempo_pred,
                'rss_antes_MiB':rss,'rss_depois_MiB':psutil.Process().memory_info().rss/2**20,
                'parametros':json.dumps(params,ensure_ascii=False)}
        info.update(avaliar(Y.iloc[teste],pred,G.iloc[teste]))
        previsao = base.iloc[teste][['ID','grupo',ALVO]].assign(fold=fold,cenario=cenario,modelo=nome,previsto=pred)
        return model, info, previsao


    def rodar_experimentos():
        """Executa cenários e mantém registro de erros, sem fabricar resultados."""
        metricas, previsoes, falhas_modelo, interpretaveis = [], [], [], {}
        nomes = ['Mediana']+list(modelos_tradicionais())+(['TabPFN_v2'] if EXECUTAR_TABPFN else [])
        for fold, cenario, treino, teste in splits:
            for nome in nomes:
                try:
                    model, info, pred = executar_ajuste(fold,cenario,nome,treino,teste)
                    metricas.append(info); previsoes.append(pred)
                    if nome == 'RF' and cenario in ['A','B']:
                        interpretaveis[(fold,cenario,nome)] = (model,treino,teste)
                    print(f'{fold} {cenario} {nome}: MAE={info["MAE"]:.2f}', flush=True)
                    del model; gc.collect()
                except Exception as erro:
                    falhas_modelo.append({'fold':fold,'cenario':cenario,'modelo':nome,'erro':str(erro)})
                    print(f'{fold} {cenario} {nome}: FALHA — {erro}',flush=True)
                pd.DataFrame(metricas).to_csv(RESULTADOS/'metricas_folds.csv',index=False)
                if previsoes: pd.concat(previsoes,ignore_index=True).to_csv(RESULTADOS/'previsoes.csv',index=False)
                pd.DataFrame(falhas_modelo,columns=['fold','cenario','modelo','erro']).to_csv(RESULTADOS/'falhas.csv',index=False)
        if not metricas: raise RuntimeError('Nenhum modelo executado; consulte falhas.csv.')
        return pd.DataFrame(metricas),pd.concat(previsoes,ignore_index=True),pd.DataFrame(falhas_modelo),interpretaveis

    metricas, previsoes, falhas_modelo, interpretaveis = rodar_experimentos()

    ctx.update({
        'executar_ajuste': executar_ajuste,
        'falhas_modelo': falhas_modelo,
        'interpretaveis': interpretaveis,
        'metricas': metricas,
        'previsoes': previsoes,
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
    splits = ctx['splits']
    sup = ctx['sup']

    # Atividade do professor — p. 15

    def importancia_agrupada(model, teste, fold, cenario):
        """Permuta atributos em blocos coerentes, calculando aumento do MAE."""
        xt, yt = X.iloc[teste].copy(), Y.iloc[teste]
        ref = mean_absolute_error(yt, model.predict(xt))
        blocos = {'profundidade':NUM[:2], 'faixa_tamanho':NUM[2:], **{c:[c] for c in CAT}}
        rng = np.random.default_rng(SEED+fold)
        linhas = []
        for nome, cols in blocos.items():
            for repeticao in range(3):
                xp = xt.copy(); xp[cols] = xt[cols].iloc[rng.permutation(len(xt))].to_numpy()
                linhas.append({'fold':fold,'cenario':cenario,'modelo':'RF','atributo':nome,
                               'repeticao':repeticao+1,'delta_MAE':mean_absolute_error(yt,model.predict(xp))-ref})
        return linhas


    def sensibilidade_profundidade(model, teste, fold, cenario):
        """Varia dois limites juntos apenas em intervalos observados no treino B."""
        b = next(t for f,c,t,_ in splits if f==fold and c=='B')
        observados = set(map(tuple, X.iloc[b][NUM[:2]].drop_duplicates().to_numpy()))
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
    imp, sens = pd.DataFrame(imp),pd.DataFrame(sens)
    imp.to_csv(RESULTADOS/'importancia_permutacao.csv',index=False)
    sens.to_csv(RESULTADOS/'sensibilidade_profundidade.csv',index=False)
    if not imp.empty: display(imp.groupby(['cenario','atributo']).delta_MAE.mean().unstack(0).round(2))
    if not sens.empty: display(sens)

    ctx.update({
        'imp': imp,
        'sens': sens,
    })
    return ctx
