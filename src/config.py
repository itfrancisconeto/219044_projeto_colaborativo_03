"""Configuração compartilhada, caminhos e empacotamento (slides 13, 17–18)."""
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
    NUM, CAT = num[:4], cat.copy()
    versoes = {b: version(b) for b in ['pandas','numpy','matplotlib','openpyxl','scikit-learn']}
    print('Python:', platform.python_version(), '| CPU:', platform.machine())
    print(versoes)
    return dict(RAIZ=raiz, SEED=42, LIMITE=20, LIMITES=[10,15,20,30,40,50], N_FOLDS=5,
        ARQUIVO=raiz/'data'/NOME_EXCEL, PASTA=pasta, RESULTADOS=pasta,
        DOI='10.5281/zenodo.20806151', ARTIGO='10.5194/essd-2026-536',
        MD5_PUBLICADO='9900e8814efde19aed1f54ec88bd1bf1', alvo='abundance_numeric',
        sup=sup, inf=inf, metodo=metodo, num=num, cat=cat,
        BIB=['Author','Title','Publication year','Journal'],
        ORDEM=['Superficial','Profunda','Transição','Pontual','Sem profundidade','Intervalo inválido'],
        VERSOES=versoes, ALVO='abundance_corrected', NUM=NUM, CAT=CAT, PREDITORES=NUM+CAT,
        LIMIAR=20, K_EXTERNO=3, K_INTERNO=2, N_JOBS=2,
        EXECUTAR_TABPFN=executar_tabpfn,
        # Orçamento de treinamento — slide 13.
        N_SUPERFICIAIS=375,
        N_PROFUNDOS=125,
        # Configuração do TabPFN para CPU.
        TABPFN_ESTIMADORES=1,
        TABPFN_THREADS=2,
        TABPFN_LOTE=16,
        ARQUIVO_UNIDADES=raiz/'data'/'unidades_confirmadas.csv')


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
