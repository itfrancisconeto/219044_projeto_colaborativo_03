"""Configuração compartilhada, caminhos e empacotamento (T09 e T13)."""
from pathlib import Path
from importlib.metadata import version
from zipfile import ZipFile, ZIP_DEFLATED
import platform

RAIZ = Path(__file__).resolve().parents[1]
NOME_EXCEL = 'A global dataset of soil microplastics (2005-2026).xlsx'


def criar_contexto(raiz=RAIZ, executar_tabpfn=True):
    """Centraliza os parâmetros originais e caminhos absolutos do projeto."""
    raiz = Path(raiz).resolve()
    pasta = raiz / 'results'
    pasta.mkdir(parents=True, exist_ok=True)
    sup, inf = 'Upper depth (cm)', 'Lower depth (cm)'
    metodo = 'Identification and Quantification of MPs'
    num = [sup, inf, 'Size min(μm)', 'Size max(μm)', 'SOC/SOM (g/kg)', 'Clay (%)', 'Silt (%)', 'Sand (%)', 'pH']
    cat = ['Land use', 'Sample pretreatment', metodo]
    NUM, CAT = num[:4] + ['Latitude', 'Longitude'], cat.copy()
    versoes = {b: version(b) for b in ['pandas','numpy','matplotlib','openpyxl','scikit-learn']}
    print('Python:', platform.python_version(), '| CPU:', platform.machine())
    print(versoes)

    MODELOS_ATIVOS = {
        'Mediana': True,
        'RF': True,
        'XGBoost': True,
        'LightGBM': True,
        'CatBoost': True,
        'MLP': False,
        'TabPFN_v2': True
    }

    MODELOS_ATIVOS['TabPFN_v2'] = MODELOS_ATIVOS['TabPFN_v2'] and executar_tabpfn

    return dict(RAIZ=raiz, SEED=42, LIMITE=20, LIMITES=[10,15,20,30,40,50], N_FOLDS=5,
        ARQUIVO=raiz/'data'/NOME_EXCEL, PASTA=pasta, RESULTADOS=pasta,
        DOI='10.5281/zenodo.20806151', ARTIGO='10.5194/essd-2026-536',
        MD5_PUBLICADO='9900e8814efde19aed1f54ec88bd1bf1', alvo='abundance_numeric',
        sup=sup, inf=inf, metodo=metodo, num=num, cat=cat,
        BIB=['Author','Title','Publication year','Journal'],
        ORDEM=['Superficial','Profunda','Transição','Pontual','Sem profundidade','Intervalo inválido'],
        VERSOES=versoes, ALVO='abundance_corrected', NUM=NUM, CAT=CAT, PREDITORES=NUM+CAT,
        LIMIAR=20, K_EXTERNO=3, K_INTERNO=2, N_JOBS=2,
        USAR_LOG_ALVO=True,
        QUANTIL_OUTLIERS=1.0,
        PUBLICACOES_EXCLUIDAS=['E139', 'E048', 'E243', 'E271', 'E200', 'E276', 'E209', 'E089', 'E126'],
        MODELOS_ATIVOS=MODELOS_ATIVOS,
        EXECUTAR_TABPFN=MODELOS_ATIVOS['TabPFN_v2'],
        CENARIOS_ATIVOS={'A': True, 'B': False, 'C': False},
        # Configuração dos modelos tradicionais.
        USAR_BLOCOS_MODELOS_TRADICIONAIS=True,
        TRADICIONAIS_MAX_REGISTROS=500,
        # Configuração do TabPFN para CPU.
        TABPFN_MAX_REGISTROS=500,
        TABPFN_AGREGACAO='mean',
        TABPFN_ESTIMADORES=1,
        TABPFN_THREADS=2,
        TABPFN_LOTE=16,
        USAR_FILTRO_UNIDADES=False, # partículas/kg
        ARQUIVO_UNIDADES=raiz/'data'/'unidades_confirmadas.csv')


def configuracao_modelos(ctx):
    """Centraliza os parâmetros explícitos dos modelos e suas grades de busca."""
    SEED = ctx['SEED']
    N_JOBS = ctx['N_JOBS']

    return {
        'Mediana': {
            'parametros': {'strategy':'median'}
        },
        'RF': {
            'parametros': {'n_estimators':100, 'random_state':SEED, 'n_jobs':N_JOBS},
            'grade': {'min_samples_leaf':[2,8]}
        },
        'XGBoost': {
            'parametros': {'n_estimators':100, 'learning_rate':.08, 'random_state':SEED, 'n_jobs':N_JOBS},
            'grade': {'max_depth':[3,6]}
        },
        'LightGBM': {
            'parametros': {'n_estimators':100, 'learning_rate':.08, 'random_state':SEED,
                           'n_jobs':N_JOBS, 'verbosity':-1, 'objective': 'regression_l1'},
            'grade': {'num_leaves':[15,31]}
        },
        'CatBoost': {
            'parametros': {'iterations':100, 'learning_rate':.08, 'random_seed':SEED,
                           'thread_count':N_JOBS, 'verbose':False, 'allow_writing_files':False},
            'depth_inicial': 4,
            'grade': {'depth':[4,6]}
        },
        'MLP': {
            'parametros': {'max_iter':250, 'random_state':SEED, 'early_stopping':False},
            'grade': {'hidden_layer_sizes':[(32,), (64,32)]}
        },
        'TabPFN_v2': {
            'versao': '2.0.9',
            'parametros': {'device':'cpu', 'n_estimators':ctx['TABPFN_ESTIMADORES'],
                           'random_state':SEED, 'ignore_pretraining_limits':False,
                           'fit_mode':'low_memory', 'memory_saving_mode':True, 'n_jobs':1},
            # Apenas metadado: o modelo utiliza pesos pré-treinados, sem fine-tuning.
            'fine_tuning': False
        },
        'pre_processamento': {
            'imputacao_numerica': {'strategy':'median', 'keep_empty_features':True},
            'imputacao_categorica': {'strategy':'constant', 'fill_value':'__AUSENTE__'},
            'codificacao': {'handle_unknown':'ignore', 'sparse_output':False, 'min_frequency':5},
            'transformacao_alvo': {'check_inverse':False}
        },
        'GridSearchCV': {
            'scoring':'neg_mean_absolute_error', 'n_jobs':1, 'error_score':'raise'
        }
    }


def compactar_resultados(pasta, eda=False):
    """Compacta apenas saídas da etapa escolhida, sem incluir os próprios ZIPs."""
    pasta = Path(pasta)
    nome = 'eda_resultados.zip' if eda else 'resultados_experimentos_profundidade.zip'
    arquivos = [p for p in sorted(pasta.iterdir()) if p.is_file() and not p.name.startswith('.')
                and p.suffix != '.zip' and p.name.startswith('eda_') == eda]
    with ZipFile(pasta/nome, 'w', ZIP_DEFLATED) as pacote:
        for arquivo in arquivos:
            pacote.write(arquivo, arquivo.name)
    return pasta/nome
