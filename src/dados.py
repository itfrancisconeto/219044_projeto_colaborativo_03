"""Importação, EDA e preparação dos dados (seções 3–7)."""
import hashlib, json, platform
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from IPython.display import display
from .config import compactar_resultados


def importar(ctx):
    """T04 e T05 — Proveniência e importação (FAIR — F, A, R)."""
    # Dependências explícitas das etapas anteriores.
    ARQUIVO = ctx['ARQUIVO']
    MD5_PUBLICADO = ctx['MD5_PUBLICADO']

    # Marcos T04, T05 e T14.

    def carregar_base(nome_arquivo):
        """Carrega as duas abas sem alterar o arquivo de origem."""
        arquivo = Path(nome_arquivo)
        if not arquivo.exists():
            try:
                from google.colab import files
            except ImportError:
                raise FileNotFoundError(f'Coloque o Excel em {nome_arquivo}.')
            enviados = files.upload()
            nomes = [nome for nome in enviados if nome.lower().endswith('.xlsx')]
            if len(nomes) != 1:
                raise ValueError('Envie exatamente um arquivo Excel da base.')
            # Preserva os bytes recebidos no local padronizado do projeto.
            arquivo.parent.mkdir(parents=True, exist_ok=True)
            arquivo.write_bytes(enviados[nomes[0]])
        df = pd.read_excel(arquivo, sheet_name='information')
        df.columns = df.columns.str.strip()
        caracteristicas = pd.read_excel(arquivo, sheet_name='characteristics', header=[0, 1])
        return arquivo, df, caracteristicas


    def identificar_arquivo(arquivo):
        """Calcula hashes e compara com o checksum publicado no Zenodo."""
        conteudo = arquivo.read_bytes()
        md5 = hashlib.md5(conteudo).hexdigest()
        return {'arquivo': arquivo.name, 'bytes': len(conteudo), 'md5': md5,
                'sha256': hashlib.sha256(conteudo).hexdigest(),
                'md5_zenodo': MD5_PUBLICADO, 'md5_coincide': md5 == MD5_PUBLICADO}

    arquivo, df, caracteristicas = carregar_base(ARQUIVO)
    identidade = identificar_arquivo(arquivo)
    display(pd.Series(identidade, name='valor').to_frame())
    if not identidade['md5_coincide']:
        print('Checksum local registrado; identidade com a fonte oficial não demonstrada.')

    ctx.update({
        'arquivo': arquivo,
        'caracteristicas': caracteristicas,
        'df': df,
        'identidade': identidade,
    })
    return ctx


def auditar_estrutura(ctx):
    """T05 — Estrutura tabular, tipos e vínculo entre abas (FAIR — I)."""
    # Dependências explícitas das etapas anteriores.
    caracteristicas = ctx['caracteristicas']
    df = ctx['df']

    # Marcos T05 e T14.

    def auditar_abas(df, caracteristicas):
        """Confere unicidade, correspondência de IDs e coerência do uso do solo."""
        id_char = caracteristicas.iloc[:, 0]
        uso_char = caracteristicas.iloc[:, 1]
        a, b = set(df.ID.dropna()), set(id_char.dropna())
        # Comparação somente quando cada ID identifica uma linha.
        divergencias = None
        if df.ID.is_unique and id_char.is_unique:
            pares = df[['ID', 'Land use']].merge(pd.DataFrame({'ID': id_char, 'uso_char': uso_char}), on='ID')
            divergencias = int((pares['Land use'].fillna('').astype(str).str.strip() != pares.uso_char.fillna('').astype(str).str.strip()).sum())
        return {'linhas_information': len(df), 'colunas_information': df.shape[1],
                'linhas_characteristics': len(caracteristicas), 'colunas_characteristics': caracteristicas.shape[1],
                'ID_ausente_information': int(df.ID.isna().sum()), 'ID_ausente_characteristics': int(id_char.isna().sum()),
                'ID_repetido_information': int(df.ID.duplicated().sum()), 'ID_repetido_characteristics': int(id_char.duplicated().sum()),
                'ID_so_information': len(a-b), 'ID_so_characteristics': len(b-a), 'uso_solo_divergente': divergencias}

    estrutura = auditar_abas(df, caracteristicas)
    display(pd.Series(estrutura, name='valor').to_frame())
    display(df.head(3))
    display(df.dtypes.to_frame('tipo'))

    ctx.update({
        'estrutura': estrutura,
    })
    return ctx


def diagnosticar(ctx):
    """T05 e T14 — Qualidade: ausências, duplicações e valores inválidos."""
    # Dependências explícitas das etapas anteriores.
    alvo = ctx['alvo']
    df = ctx['df']
    inf = ctx['inf']
    num = ctx['num']
    sup = ctx['sup']

    # Marcos T05 e T14.

    def padronizar_ausencias(df):
        """Normaliza espaços e marcadores textuais de ausência na cópia."""
        dados = df.copy()
        for c in dados.select_dtypes(include=['object', 'string']):
            s = dados[c].astype('string').str.strip()
            dados[c] = s.mask(s.str.casefold().isin(['', 'na', 'n/a', 'null', 'nan', 'none', 'not available', 'no data', 'unknown']))
        return dados


    def diagnosticar_qualidade(dados):
        """Resume tipo, ausências e valores distintos por coluna."""
        return pd.DataFrame({'tipo': dados.dtypes.astype(str), 'ausentes': dados.isna().sum(),
                             'ausentes_pct': dados.isna().mean()*100, 'distintos': dados.nunique()})


    def converter_numericos(dados, colunas):
        """Converte números de forma conservadora e conta textos não convertidos."""
        valores = dados[colunas].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
        falhas = (dados[colunas].notna() & valores.isna()).sum().rename('nao_numericos')
        return valores, falhas


    dados = padronizar_ausencias(df)
    qualidade = diagnosticar_qualidade(dados)
    valores, falhas = converter_numericos(dados, num + [alvo, 'abundance_corrected', 'CF', 'Latitude', 'Longitude'])
    qualidade = qualidade.join(falhas)
    cols_sem_id = dados.columns.drop('ID')
    duplicatas = dados.loc[dados.duplicated(subset=cols_sem_id, keep=False), ['ID', 'Title', sup, inf, alvo]]
    print('Duplicatas exatas:', df.duplicated().sum())
    print('Repetições além da primeira sem ID:', dados.duplicated(subset=cols_sem_id).sum())
    display(duplicatas)
    display(qualidade.round(2))

    ctx.update({
        'dados': dados,
        'duplicatas': duplicatas,
        'qualidade': qualidade,
        'valores': valores,
    })
    return ctx


def documentar_variaveis(ctx):
    """T05 — Alvo, preditores candidatos e dicionário (FAIR — I, R)."""
    # Dependências explícitas das etapas anteriores.
    alvo = ctx['alvo']
    caracteristicas = ctx['caracteristicas']
    dados = ctx['dados']
    inf = ctx['inf']
    metodo = ctx['metodo']
    qualidade = ctx['qualidade']
    sup = ctx['sup']
    valores = ctx['valores']

    # Marcos T05 e T13.

    def criar_dicionario(dados):
        """Documenta significado, unidade e papel de cada campo de information."""
        desc = {
          'ID': ('Identificador de registro', '—', 'chave'),
          'Original Land use': ('Uso original do solo', 'categoria', 'metadado'),
          'Land use': ('Uso harmonizado do solo', 'categoria', 'candidato'),
          'Sample pretreatment': ('Pré-tratamento da amostra', 'texto', 'candidato'),
          metodo: ('Identificação e quantificação de MPs', 'texto', 'candidato'),
          'Matching degree': ('Grau de correspondência analítica', 'confirmar escala', 'auditar; não usar'),
          'Size min(μm)': ('Limite inferior de tamanho reportado', 'μm', 'candidato condicional'),
          'Size max(μm)': ('Limite superior de tamanho reportado', 'μm', 'candidato condicional'),
          'Publication year': ('Ano de publicação', 'ano', 'grupo / diagnóstico'),
          'Sampling date': ('Data de coleta na precisão original', 'data / texto', 'diagnóstico'),
          'Author': ('Autor da publicação', 'texto', 'grupo'), 'Title': ('Título da publicação', 'texto', 'grupo'),
          'Journal': ('Periódico da publicação', 'texto', 'grupo'), 'Location': ('Local de coleta reportado', 'texto', 'diagnóstico'),
          'Latitude': ('Latitude geográfica', 'graus', 'diagnóstico'), 'Longitude': ('Longitude geográfica', 'graus', 'diagnóstico'),
          'Layer': ('Identificador/ordem de camada reportada', 'código', 'diagnóstico'),
          sup: ('Limite superior da amostragem', 'cm', 'candidato'), inf: ('Limite inferior da amostragem', 'cm', 'candidato'),
          alvo: ('Abundância numérica antes da correção de tamanho', 'itens/kg quando aplicável; auditar', 'alvo exploratório'),
          'CF': ('Fator de correção pela faixa de tamanho', 'adimensional', 'não usar'),
          'abundance_corrected': ('Abundância corrigida por faixa de tamanho', 'auditar', 'não usar'),
          'Size range': ('Intervalos de tamanho observados/reportados', 'texto', 'não usar'),
          'Dominant size range': ('Faixa dominante de tamanho', 'texto', 'não usar'),
          'Dominant polymer': ('Polímero dominante', 'categoria', 'não usar'),
          'Standardized Size Bin': ('Classe de tamanho padronizada', 'categoria', 'não usar'),
          'Dominant shape': ('Forma dominante', 'categoria', 'não usar'),
          'SOC/SOM (g/kg)': ('Carbono orgânico ou matéria orgânica', 'g/kg; distinguir SOC/SOM', 'candidato condicional'),
          'Clay (%)': ('Fração de argila', '%', 'candidato condicional'), 'Silt (%)': ('Fração de silte', '%', 'candidato condicional'),
          'Sand (%)': ('Fração de areia', '%', 'candidato condicional'), 'pH': ('pH do solo', 'adimensional', 'candidato condicional')}
        tab = pd.DataFrame.from_dict(desc, orient='index', columns=['descricao', 'unidade', 'papel'])
        return tab.reindex(dados.columns).join(qualidade[['tipo', 'ausentes_pct']])


    dicionario = criar_dicionario(dados)
    dicionario.loc[ctx['ALVO'], 'papel'] = 'alvo experimental'
    dicionario.loc[ctx['PREDITORES'], 'papel'] = 'preditor selecionado'
    esquema_characteristics = pd.DataFrame([{'grupo': a, 'categoria': b if not str(b).startswith('Unnamed:') else '',
        'unidade': '%' if i >= 2 else '—', 'papel': 'descrição de partículas; não usar como preditor' if i >= 2 else 'chave/metadado'}
        for i, (a,b) in enumerate(caracteristicas.columns)])
    display(dicionario)
    print('Valores numéricos não negativos:', valores[alvo].ge(0).sum())
    print('Valores corrigidos não ausentes:', valores['abundance_corrected'].notna().sum())

    ctx.update({
        'dicionario': dicionario,
        'esquema_characteristics': esquema_characteristics,
    })
    return ctx


def agrupar_estudos(ctx):
    """T05 e T09 — Grupos de estudos, cobertura e dependência."""
    # Dependências explícitas das etapas anteriores.
    BIB = ctx['BIB']
    PASTA = ctx['PASTA']
    dados = ctx['dados']

    # Marcos T05 e T09.

    def normalizar(s):
        """Normaliza texto bibliográfico sem alterar a referência original."""
        return s.astype('string').str.casefold().str.strip().str.replace(r'\s+', ' ', regex=True)


    def identificar_estudos(dados):
        """Identifica publicações e gera códigos estáveis a partir da chave ordenada."""
        refs = dados[BIB].apply(normalizar)
        ok = refs.notna().all(axis=1)
        chave = refs.loc[ok].agg(' | '.join, axis=1)
        mapa = {k: f'E{i:03d}' for i, k in enumerate(sorted(chave.unique()), 1)}
        return chave.reindex(dados.index).map(mapa), chave.reindex(dados.index)


    def salvar_figura(nome):
        """Salva a figura atual e a apresenta no notebook."""
        plt.tight_layout(); plt.savefig(PASTA / ('eda_' + nome), dpi=150, bbox_inches='tight'); plt.show(); plt.close()


    grupo, chave = identificar_estudos(dados)
    origens = dados[['ID'] + BIB].assign(grupo=grupo, chave=chave)
    estudos = origens.groupby('grupo').agg(registros=('ID','size'), titulo=('Title','first'), ano=('Publication year','first'))
    print('Publicações identificadas:', len(estudos), '| registros sem grupo:', grupo.isna().sum())
    print('Pares latitude/longitude distintos:', dados[['Latitude','Longitude']].dropna().drop_duplicates().shape[0])
    locais = dados[['Latitude','Longitude']].assign(grupo=grupo).dropna()
    compartilhados = locais.groupby(['Latitude','Longitude']).grupo.nunique()
    print('Pares geográficos associados a mais de uma publicação:', compartilhados.gt(1).sum())
    display(estudos.nlargest(10, 'registros'))
    dados['Publication year'].value_counts().sort_index().plot.bar(figsize=(10,3), title='Registros por ano de publicação')
    plt.ylabel('Registros'); salvar_figura('anos_publicacao.png')

    ctx.update({
        'estudos': estudos,
        'grupo': grupo,
        'origens': origens,
        'salvar_figura': salvar_figura,
    })
    return ctx



def auditar_marco_inicial(ctx):
    """Complementa a auditoria técnica, sem alterar dados, filtros ou folds."""
    import re
    from itertools import combinations

    dados, grupo = ctx['dados'], ctx['grupo']
    valores = ctx['valores']
    pasta = ctx['PASTA']
    datas = dados['Sampling date'].astype('string').str.strip()
    # A precisão do campo varia (ano, mês, dia e intervalos). Trabalhamos
    # somente com anos explícitos, sem imputar datas nem usar ano de publicação.
    def anos_coleta(data):
        if pd.isna(data):
            return (None, None)
        partes = re.fullmatch(r'(\d{4})(?:\s*\.\s*\d{1,2}){0,2}(?:\s*[-–]\s*(\d{4})(?:\s*\.\s*\d{1,2}){0,2})?', str(data))
        if partes is None:
            return (None, None)
        inicio = int(partes[1])
        fim = int(partes[2]) if partes[2] else inicio
        return (inicio, fim) if inicio <= fim else (None, None)

    tempo = pd.DataFrame(datas.map(anos_coleta).tolist(), index=dados.index,
                         columns=['ano_inicial', 'ano_final']).astype('Int64')
    tempo = tempo.assign(ID=dados.ID, grupo=grupo, data_original=dados['Sampling date'])
    tempo['situacao'] = 'ano identificado'
    tempo.loc[datas.isna(), 'situacao'] = 'ausente'
    tempo.loc[datas.notna() & tempo.ano_inicial.isna(), 'situacao'] = 'não interpretado'
    tempo.to_csv(pasta/'eda_auditoria_datas.csv', index=False)
    print('Dimensão temporal — datas de coleta, não anos de publicação:')
    display(tempo.situacao.value_counts().rename('registros').to_frame())
    periodos = tempo.dropna(subset=['ano_inicial', 'ano_final'])
    if not periodos.empty:
        print(f'Anos de coleta reportados: {periodos.ano_inicial.min()}–{periodos.ano_final.max()}.')
        print('Intervalos entre anos distintos:', int(periodos.ano_inicial.ne(periodos.ano_final).sum()))
        display(periodos.groupby(['ano_inicial', 'ano_final']).size().rename('registros').to_frame())
    print('Percentual de datas ausentes:', round(datas.isna().mean()*100, 2))

    # Triagem conservadora: coordenadas exatamente iguais em publicações distintas.
    # Sobreposição de anos é apenas um indício; não identifica campanhas.
    locais = valores[['Latitude', 'Longitude']].join(tempo[['ID', 'grupo', 'ano_inicial', 'ano_final']])
    locais = locais.dropna(subset=['Latitude', 'Longitude', 'grupo'])
    linhas = []
    for (lat, lon), local in locais.groupby(['Latitude', 'Longitude']):
        for (g1, a), (g2, b) in combinations(local.groupby('grupo'), 2):
            intervalos_a = a[['ano_inicial', 'ano_final']].dropna().drop_duplicates()
            intervalos_b = b[['ano_inicial', 'ano_final']].dropna().drop_duplicates()
            sobrepoe = any(i <= l and k <= j for i, j in intervalos_a.itertuples(index=False, name=None)
                           for k, l in intervalos_b.itertuples(index=False, name=None))
            incerto = a.ano_inicial.isna().any() or b.ano_inicial.isna().any()
            status = ('anos sobrepostos' if sobrepoe else
                      'datas insuficientes' if incerto else 'anos sem sobreposição')
            linhas.append(dict(Latitude=lat, Longitude=lon, grupo_1=g1, grupo_2=g2,
                               registros_1=len(a), registros_2=len(b), situacao=status))
    pares = pd.DataFrame(linhas, columns=['Latitude', 'Longitude', 'grupo_1', 'grupo_2',
                                         'registros_1', 'registros_2', 'situacao'])
    pares.to_csv(pasta/'eda_candidatos_campanhas.csv', index=False)
    print('Unidade de agrupamento: publicação; independência entre campanhas não confirmada.')
    print('Publicações:', len(ctx['estudos']), '| registros sem grupo:', grupo.isna().sum())
    print('Locais reportados distintos:', dados['Location'].nunique(),
          '| pares de coordenadas distintos:', valores[['Latitude', 'Longitude']].dropna().drop_duplicates().shape[0])
    print('Coordenadas compartilhadas entre publicações:', pares[['Latitude', 'Longitude']].drop_duplicates().shape[0])
    print('Pares de publicações por local (triagem, não confirmação de campanha):')
    display(pares.situacao.value_counts().rename('pares').to_frame())
    if not pares.empty:
        display(pares.groupby(['grupo_1', 'grupo_2', 'situacao']).size().rename('locais').to_frame())
    print('Lista completa: results/eda_candidatos_campanhas.csv; conferir artigos primários para confirmar.')

    # Unidades físicas exigem evidência por ID; não inferir pelo CF ou pelo método.
    confirmados = pd.Series(False, index=dados.index)
    if ctx['ARQUIVO_UNIDADES'].is_file():
        u = pd.read_csv(ctx['ARQUIVO_UNIDADES'], dtype=str)
        if not {'ID', 'unidade', 'fonte'}.issubset(u.columns) or not u.ID.is_unique:
            raise ValueError('Auditoria de unidades: informe ID único, unidade e fonte.')
        ok = u.unidade.eq('items/kg') & u.fonte.fillna('').str.strip().ne('')
        confirmados = dados.ID.astype(str).isin(u.loc[ok, 'ID'])
    unidade = dados[['ID', 'Title']].assign(grupo=grupo, items_kg_documentado=confirmados)
    unidade.to_csv(pasta/'eda_auditoria_unidades.csv', index=False)
    print('Unidades — registros com items/kg documentado na auditoria externa:', int(confirmados.sum()),
          '| sem essa confirmação:', int((~confirmados).sum()))
    print('Sem confirmação não significa unidade incorreta. CF não comprova unidade física.')

    # A cópia de referência continua sendo a utilizada no projeto.
    print('Proveniência — DOI:', ctx['DOI'])
    display(pd.Series(ctx['identidade'], name='valor').to_frame())
    if not ctx['identidade']['md5_coincide']:
        print('MD5 divergente: identidade binária com Zenodo não demonstrada; causa não confirmada.')
        oficial = ctx['ARQUIVO'].parent/'zenodo_original.xlsx'
        if oficial.is_file():
            md5 = hashlib.md5(oficial.read_bytes()).hexdigest()
            print('MD5 da cópia oficial fornecida:', md5)
            if md5 == ctx['MD5_PUBLICADO']:
                for aba, header in [('information', 0), ('characteristics', [0, 1])]:
                    local = pd.read_excel(ctx['ARQUIVO'], sheet_name=aba, header=header)
                    original = pd.read_excel(oficial, sheet_name=aba, header=header)
                    try:
                        pd.testing.assert_frame_equal(local, original, check_dtype=False, check_exact=True)
                        print(aba, ': conteúdo tabular idêntico na ordem original; bytes distintos.')
                    except AssertionError:
                        print(aba, ': conteúdo, esquema ou ordem diferem; revisar antes de trocar a base.')
            else:
                print('Cópia auxiliar não corresponde ao MD5 publicado; comparação inconclusiva.')
        else:
            print('Para comparar o conteúdo, forneça data/zenodo_original.xlsx (download do DOI).')
    return ctx


def analisar_alvo(ctx):
    """T05 e T14 — Distribuição da abundância e valores extremos."""
    # Dependências explícitas das etapas anteriores.
    alvo = ctx['alvo']
    salvar_figura = ctx['salvar_figura']
    valores = ctx['valores']

    # Marcos T05 e T14.

    def resumir_alvo(y):
        """Calcula descritivas e extremos pelo IQR, mantendo zeros válidos."""
        y = y[y.ge(0)].dropna()
        q1, q3 = y.quantile([.25, .75])
        r = y.describe(percentiles=[.25, .5, .75, .95, .99]).to_dict()
        r.update(zeros=int(y.eq(0).sum()), extremos_IQR=int(((y < q1-1.5*(q3-q1)) | (y > q3+1.5*(q3-q1))).sum()))
        return pd.Series(r)


    y = valores[alvo]
    y_valido = y[y.ge(0)]
    resumo_alvo = resumir_alvo(y)
    display(resumo_alvo.to_frame('valor'))
    print('Alvos ausentes/não numéricos:', y.isna().sum(), '| negativos:', y.lt(0).sum())
    plt.figure(figsize=(8,3)); y_valido.hist(bins=40); plt.xlabel('Abundância numérica reportada'); plt.ylabel('Registros'); salvar_figura('alvo_original.png')
    plt.figure(figsize=(8,3)); np.log1p(y_valido).hist(bins=40); plt.xlabel('log(1 + abundância numérica)'); plt.ylabel('Registros'); salvar_figura('alvo_log_visual.png')

    # Cauda superior da variável-alvo efetivamente utilizada nos modelos.
    corrigida = valores[ctx['ALVO']]
    validos = corrigida[corrigida.ge(0) & np.isfinite(corrigida)]
    quantil = ctx['QUANTIL_OUTLIERS']
    limite_outliers = validos.quantile(quantil)
    outlier_extremo = corrigida.gt(limite_outliers) & np.isfinite(corrigida)
    outliers = ctx['dados'].loc[outlier_extremo, ['ID', 'Title', ctx['sup'], ctx['inf'], alvo, 'CF']].copy()
    outliers['grupo'] = ctx['grupo'][outlier_extremo]
    outliers[ctx['ALVO']] = corrigida[outlier_extremo]
    outliers = outliers.sort_values(ctx['ALVO'], ascending=False)
    print(f'Outliers extremos (quantil {quantil:.1%}): {len(outliers)} registros; limite superior = {limite_outliers:.2f}.')
    display(outliers)
    plt.figure(figsize=(10, 4))
    plt.scatter(ctx['dados'].loc[validos.index, 'ID'], np.log1p(validos), s=8, alpha=.35, label='Abundância corrigida')
    plt.scatter(outliers.ID, np.log1p(outliers[ctx['ALVO']]), s=25, color='red', label='Outliers a excluir da base analítica')
    plt.axhline(np.log1p(limite_outliers), color='red', linestyle='--', label=f'Quantil {quantil:.1%}')
    plt.xlabel('ID da amostra'); plt.ylabel('log(1 + abundância corrigida)'); plt.legend()
    salvar_figura('outliers_abundancia_corrigida.png')
    outliers.to_csv(ctx['PASTA']/'eda_outliers_abundancia_corrigida.csv', index=False)

    ctx.update({
        'outlier_extremo': outlier_extremo,
        'criterio_outliers': {'alvo': ctx['ALVO'], 'quantil': quantil, 'limite_superior': float(limite_outliers),
                             'regra': 'estritamente acima do quantil global dos valores corrigidos finitos e não negativos',
                             'n_sinalizados': len(outliers), 'natureza': 'recorte exploratório pós-hoc, não validação de unidade'},
        'resumir_alvo': resumir_alvo,
        'resumo_alvo': resumo_alvo,
        'y': y,
    })
    return ctx


def analisar_profundidade(ctx):
    """T05 e T14 — Profundidade: definição do recorte e análise de sensibilidade exploratória."""
    # Dependências explícitas das etapas anteriores.
    LIMITE = ctx['LIMITE']
    LIMITES = ctx['LIMITES']
    ORDEM = ctx['ORDEM']
    dados = ctx['dados']
    grupo = ctx['grupo']
    inf = ctx['inf']
    salvar_figura = ctx['salvar_figura']
    sup = ctx['sup']
    valores = ctx['valores']
    y = ctx['y']

    # Marcos T05 e T14.

    def classificar_profundidade(u, l, limite):
        """Classifica intervalos completos sem confundir amostras de transição."""
        classe = pd.Series('Sem profundidade', index=u.index, dtype='string')
        completos = u.notna() & l.notna()
        validos = completos & u.ge(0) & l.ge(u)
        classe.loc[completos & ~validos] = 'Intervalo inválido'
        classe.loc[validos & l.eq(u)] = 'Pontual'
        intervalo = validos & l.gt(u)
        classe.loc[intervalo & l.le(limite)] = 'Superficial'
        classe.loc[intervalo & u.ge(limite)] = 'Profunda'
        classe.loc[intervalo & u.lt(limite) & l.gt(limite)] = 'Transição'
        return classe


    def resumir_camadas(classe):
        """Conta registros totais, alvos válidos e publicações em cada camada."""
        t = pd.DataFrame({'camada': classe, 'alvo_valido': y.ge(0), 'grupo': grupo})
        r = t.groupby('camada').agg(registros=('alvo_valido','size'), alvos_validos=('alvo_valido','sum'))
        r['estudos_alvo_valido'] = t[t.alvo_valido].groupby('camada').grupo.nunique()
        return r.reindex(ORDEM).fillna(0).astype(int)


    def comparar_limites():
        """Avalia tamanhos e número de grupos para diferentes limiares."""
        linhas = []
        for limite in LIMITES:
            c = classificar_profundidade(valores[sup], valores[inf], limite)
            for camada in ['Superficial', 'Profunda', 'Transição']:
                m = c.eq(camada) & y.ge(0)
                linhas.append({'limite_cm': limite, 'camada': camada, 'registros': int(m.sum()), 'estudos': grupo[m].nunique()})
        return pd.DataFrame(linhas)


    camada = classificar_profundidade(valores[sup], valores[inf], LIMITE)
    camadas = resumir_camadas(camada)
    limites = comparar_limites()
    intervalos = dados.assign(alvo_valido=y.ge(0), grupo=grupo).groupby([sup, inf], dropna=False).agg(registros=('ID','size'), alvos_validos=('alvo_valido','sum'), estudos=('grupo','nunique')).sort_values('registros', ascending=False)
    display(camadas)
    display(limites.pivot(index='limite_cm', columns='camada', values=['registros','estudos']))
    display(intervalos.head(15))
    limites.pivot(index='limite_cm', columns='camada', values='registros').plot(marker='o', figsize=(8,4))
    plt.xlabel('Limiar (cm)'); plt.ylabel('Registros com alvo numérico válido'); salvar_figura('limiares_registros.png')
    limites.pivot(index='limite_cm', columns='camada', values='estudos').plot(marker='o', figsize=(8,4))
    plt.xlabel('Limiar (cm)'); plt.ylabel('Publicações'); salvar_figura('limiares_estudos.png')

    ctx.update({
        'camada': camada,
        'camadas': camadas,
        'classificar_profundidade': classificar_profundidade,
        'intervalos': intervalos,
        'limites': limites,
    })
    return ctx


def analisar_camadas(ctx):
    """T05 e T14 — Viabilidade ambiental e metodológica por camada."""
    # Dependências explícitas das etapas anteriores.
    ORDEM = ctx['ORDEM']
    camada = ctx['camada']
    cat = ctx['cat']
    dados = ctx['dados']
    estudos = ctx['estudos']
    grupo = ctx['grupo']
    metodo = ctx['metodo']
    num = ctx['num']
    resumir_alvo = ctx['resumir_alvo']
    salvar_figura = ctx['salvar_figura']
    valores = ctx['valores']
    y = ctx['y']

    # Marcos T05 e T14.

    def cobertura_preditores():
        """Mede completude efetiva dos candidatos por camada e total."""
        candidatos = valores[num].join(dados[cat])
        grupos = {'Total': y.ge(0), **{c: camada.eq(c) & y.ge(0) for c in ORDEM[:3]}}
        return pd.DataFrame({c: candidatos.loc[m].notna().mean()*100 for c,m in grupos.items()})


    def tabela_categoria(coluna):
        """Conta registros com alvo válido por categoria e camada."""
        return pd.crosstab(dados.loc[y.ge(0), coluna].fillna('Ausente'), camada[y.ge(0)]).reindex(columns=ORDEM[:3], fill_value=0)


    completude = cobertura_preditores()
    uso = tabela_categoria('Land use')
    metodos = tabela_categoria(metodo)
    metodos = metodos.sort_values('Profunda', ascending=False)
    resumo_camadas = pd.DataFrame({c: resumir_alvo(y[camada.eq(c)]) for c in ORDEM[:3]}).T
    prof = camada.eq('Profunda') & y.ge(0)
    raso = camada.eq('Superficial') & y.ge(0)
    estudos_prof = grupo[prof].value_counts().rename('registros_profundos').to_frame().join(estudos[['titulo']])
    print('Estudos com as duas camadas:', len(set(grupo[prof].dropna()) & set(grupo[raso].dropna())))
    print('Participação da maior publicação nos registros profundos (%):', round(estudos_prof.registros_profundos.max()/prof.sum()*100, 2))
    print('Métodos profundos que não aparecem na camada superficial:', len(set(dados.loc[prof, metodo].dropna())-set(dados.loc[raso, metodo].dropna())))
    display(resumo_camadas.round(2)); display(completude.round(1)); display(uso); display(metodos.head(10)); display(estudos_prof.head(10))
    completude[['Superficial','Profunda']].plot.barh(figsize=(9,6)); plt.xlabel('Completude efetiva (%)'); salvar_figura('completude_camadas.png')
    uso.plot.bar(figsize=(9,4)); plt.ylabel('Registros'); salvar_figura('uso_solo_camadas.png')
    plt.figure(figsize=(7,4)); plt.boxplot([np.log1p(y[camada.eq(c)&y.ge(0)]) for c in ORDEM[:3]], tick_labels=ORDEM[:3]); plt.ylabel('log(1 + abundância numérica)'); salvar_figura('alvo_camadas.png')
    plt.figure(figsize=(10,4))
    for c in ORDEM[:3]:
        m = camada.eq(c) & y.ge(0)
        plt.scatter(valores.loc[m,'Longitude'], valores.loc[m,'Latitude'], s=6, alpha=.45, label=c)
    plt.xlabel('Longitude (°)'); plt.ylabel('Latitude (°)'); plt.legend(); plt.xlim(-180,180); plt.ylim(-90,90); salvar_figura('distribuicao_geografica.png')

    ctx.update({
        'completude': completude,
        'estudos_prof': estudos_prof,
        'metodos': metodos,
        'resumo_camadas': resumo_camadas,
        'uso': uso,
    })
    return ctx


def validacao_preliminar(ctx):
    """T09 — Protocolo de validação preliminar — sem treinamento."""
    # Dependências explícitas das etapas anteriores.
    N_FOLDS = ctx['N_FOLDS']
    camada = ctx['camada']
    cat = ctx['cat']
    dados = ctx['dados']
    grupo = ctx['grupo']
    y = ctx['y']

    # Marcos T09.

    def construir_folds(n_folds=N_FOLDS):
        """Gera folds externos por estudos profundos e verifica disjunção."""
        elegivel = y.ge(0) & grupo.notna()
        p = dados.loc[elegivel & camada.eq('Profunda'), ['ID']].assign(grupo=grupo)
        if p.grupo.nunique() < n_folds:
            raise ValueError('Publicações profundas insuficientes para o número de folds configurado.')
        linhas, auditoria, alocacoes = [], [], []
        for fold, (_, pos) in enumerate(GroupKFold(n_splits=n_folds).split(p, groups=p.grupo), 1):
            grupos_teste = set(p.iloc[pos].grupo)
            teste = elegivel & camada.eq('Profunda') & grupo.isin(grupos_teste)
            treino_a = elegivel & camada.eq('Superficial') & ~grupo.isin(grupos_teste)
            treino_b = treino_a | (elegivel & camada.eq('Profunda') & ~grupo.isin(grupos_teste))
            assert not (set(grupo[treino_b]) & set(grupo[teste]))
            assert not (treino_b & teste).any() and (treino_a <= treino_b).all()
            linhas.append({'fold': fold, 'treino_A': int(treino_a.sum()), 'treino_B': int(treino_b.sum()),
                           'profundos_treino_B': int((treino_b & camada.eq('Profunda')).sum()), 'teste_profundo': int(teste.sum()),
                           'estudos_treino_A': grupo[treino_a].nunique(), 'estudos_treino_B': grupo[treino_b].nunique(),
                           'estudos_teste': grupo[teste].nunique()})
            for nome, m in [('treino_A', treino_a), ('treino_B', treino_b), ('teste', teste)]:
                alocacoes.append(pd.DataFrame({'ID': dados.loc[m,'ID'], 'grupo': grupo[m], 'fold': fold, 'papel': nome}))
            for c in cat:
                desconhecidos = ~dados.loc[teste,c].isin(dados.loc[treino_a,c].dropna()) & dados.loc[teste,c].notna()
                auditoria.append({'fold': fold, 'atributo': c, 'teste_sem_categoria_no_treino_A': int(desconhecidos.sum()), 'teste_n': int(teste.sum())})
        alocacoes = pd.concat(alocacoes, ignore_index=True)
        assert alocacoes.loc[alocacoes.papel.eq('teste'),'ID'].is_unique
        assert len(alocacoes.loc[alocacoes.papel.eq('teste')]) == len(p)
        return pd.DataFrame(linhas), pd.DataFrame(auditoria), alocacoes


    folds, suporte, alocacoes = construir_folds()
    folds_3, suporte_3, _ = construir_folds(3)

    K_EXTERNO = ctx['K_EXTERNO']
    ativos = ctx['CENARIOS_ATIVOS']

    if K_EXTERNO == N_FOLDS:
        folds_exibidos, suporte_exibido = folds, suporte
    elif K_EXTERNO == 3:
        folds_exibidos, suporte_exibido = folds_3, suporte_3
    else:
        folds_exibidos, suporte_exibido, _ = construir_folds(K_EXTERNO)

    colunas = ['fold']

    if ativos['A']:
        colunas += ['treino_A', 'estudos_treino_A']

    if ativos['B']:
        colunas += ['treino_B', 'profundos_treino_B', 'estudos_treino_B']

    colunas += ['teste_profundo', 'estudos_teste']

    print(f'Validação preliminar: {K_EXTERNO} folds.')
    display(folds_exibidos[colunas])

    if ativos['C']:
        print('As quantidades definitivas do cenário C são apresentadas na seção 7.')

    display(suporte_exibido.rename(columns={
        'teste_sem_categoria_no_treino_A': 'teste_sem_categoria_nas_superficiais_elegiveis'
    }))

    ctx.update({
        'alocacoes': alocacoes,
        'folds': folds,
        'folds_3': folds_3,
        'folds_exibidos': folds_exibidos,
        'suporte': suporte,
    })
    return ctx


def exportar_eda(ctx):
    """T13 e T14 — Rastreabilidade dos resultados e princípios FAIR."""
    # Dependências explícitas das etapas anteriores.
    ARTIGO = ctx['ARTIGO']
    DOI = ctx['DOI']
    LIMITE = ctx['LIMITE']
    LIMITES = ctx['LIMITES']
    N_FOLDS = ctx['N_FOLDS']
    PASTA = ctx['PASTA']
    SEED = ctx['SEED']
    VERSOES = ctx['VERSOES']
    alocacoes = ctx['alocacoes']
    alvo = ctx['alvo']
    camada = ctx['camada']
    camadas = ctx['camadas']
    cat = ctx['cat']
    completude = ctx['completude']
    dados = ctx['dados']
    dicionario = ctx['dicionario']
    duplicatas = ctx['duplicatas']
    esquema_characteristics = ctx['esquema_characteristics']
    estrutura = ctx['estrutura']
    estudos = ctx['estudos']
    estudos_prof = ctx['estudos_prof']
    folds = ctx['folds']
    folds_3 = ctx['folds_3']
    grupo = ctx['grupo']
    identidade = ctx['identidade']
    intervalos = ctx['intervalos']
    limites = ctx['limites']
    metodos = ctx['metodos']
    num = ctx['num']
    origens = ctx['origens']
    qualidade = ctx['qualidade']
    resumo_alvo = ctx['resumo_alvo']
    resumo_camadas = ctx['resumo_camadas']
    suporte = ctx['suporte']
    uso = ctx['uso']
    y = ctx['y']

    # Marcos T13 e T14.

    def exportar_csv(nome, tabela, indice=False):
        """Salva tabela em formato aberto, sem modificar a planilha original."""
        tabela.to_csv(PASTA / f'eda_{nome}.csv', index=indice, encoding='utf-8')


    def registrar_metadados():
        """Documenta proveniência, parâmetros, software e restrições de reuso."""
        return {'titulo': 'EDA de microplásticos no solo por profundidade', 'disciplina': '219044',
                'equipe': ['Francisco Dias','Gustavo Pimentel','Tiago Ribeiro'],
                'fonte': f'https://doi.org/{DOI}', 'preprint': f'https://doi.org/{ARTIGO}', 'versao_publicada': 'v1',
                'licenca_dados': 'CC BY 4.0', 'licenca_codigo': 'a definir pela equipe',
                'identidade_arquivo': identidade, 'estrutura': estrutura, 'python': platform.python_version(),
                'sistema': platform.platform(), 'bibliotecas': VERSOES, 'seed': SEED, 'limite_cm': LIMITE,
                'limites_exploratorios_cm': LIMITES, 'folds_preliminares': N_FOLDS, 'alvo': alvo,
                'unidade_alvo': 'itens/kg quando aplicável; unidade por registro a confirmar',
                'criterios': 'alvo numérico finito e não negativo; intervalo positivo; superfície: inferior <= limiar; profunda: superior >= limiar; cruzamento: transição; grupos por publicação',
                'preditores_candidatos': num+cat, 'preditores_selecionados': ctx['PREDITORES'],
                'coordenadas': 'preditores se selecionadas na configuração',
                'duplicatas': 'sinalizadas, não removidas', 'outliers': ctx['criterio_outliers'],
                'status': 'EDA real; nenhum modelo treinado; folds diagnósticos, não definitivos'}


    def registrar_instrucoes():
        """Registra o ambiente e o modo de reproduzir os resultados."""
        (PASTA/'eda_requirements.txt').write_text('\n'.join(f'{k}=={v}' for k,v in VERSOES.items())+'\n', encoding='utf-8')
        (PASTA/'eda_README.md').write_text(f"""# EDA — microplásticos no solo por profundidade

Fonte: Wu et al. (2026), https://doi.org/{DOI}, v1, CC BY 4.0. Preprint: https://doi.org/{ARTIGO}.

1. Obtenha o Excel no Zenodo ou use o arquivo local documentado em eda_metadados.json. Confira MD5 e SHA-256. O arquivo bruto não está incluído.
2. Em ambiente local, siga o README do projeto e instale as dependências em CPU.
3. Execute todas as células em ordem. Os resultados da EDA são salvos em results/ com prefixo eda_.
4. Consulte eda_dicionario_information.csv, eda_esquema_characteristics.csv e eda_metadados.json para interpretar as tabelas. As regras de classificação estão na seção 4 e os folds na seção 5.
5. Não interprete valores numéricos como itens/kg sem auditoria de unidade. Os folds são preliminares e não há resultados de regressão. Licença do código e depósito final a definir pela equipe.

Marcos T05, T09, T13, T14 e T25: consulte a matriz da seção 9 do notebook. CSV UTF-8, JSON e PNG. Os IDs referenciam o arquivo de origem identificado pelos hashes. Citar os autores da base e preprint, além das fontes primárias quando aplicável.
""", encoding='utf-8')


    tabelas = {'qualidade': (qualidade, True), 'dicionario_information': (dicionario, True),
               'esquema_characteristics': (esquema_characteristics, False), 'duplicatas_candidatas': (duplicatas, False),
               'estudos': (estudos, True), 'origens': (origens, False), 'resumo_alvo': (resumo_alvo.to_frame('valor'), True),
               'camadas': (camadas, True), 'limiares': (limites, False), 'intervalos': (intervalos, True),
               'resumo_camadas': (resumo_camadas, True), 'completude': (completude, True), 'uso_solo': (uso, True),
               'metodos': (metodos, True), 'estudos_profundos': (estudos_prof, True), 'folds': (folds, False), 'folds_alternativa_3': (folds_3, False),
               'suporte_categorias': (suporte, False), 'alocacoes_folds': (alocacoes, False),
               'registro_camadas': (pd.DataFrame({'ID': dados.ID, 'grupo': grupo, 'camada': camada, 'alvo_numerico_valido': y.ge(0)}), False)}
    for nome, (tabela, indice) in tabelas.items():
        exportar_csv(nome, tabela, indice)
    (PASTA/'eda_metadados.json').write_text(json.dumps(registrar_metadados(), ensure_ascii=False, indent=2), encoding='utf-8')
    registrar_instrucoes()
    print('Arquivos exportados em:', PASTA)
    return ctx


def concluir_eda(ctx):
    """T05 e T09 — Checklist de requisitos e decisão sobre a proposta."""
    # Dependências explícitas das etapas anteriores.
    LIMITE = ctx['LIMITE']
    PASTA = ctx['PASTA']
    camadas = ctx['camadas']
    dados = ctx['dados']
    estudos = ctx['estudos']
    folds = ctx['folds_exibidos']

    # Marcos T05 e T09.

    def concluir_eda():
        """Resume a viabilidade sem extrapolar conclusões de modelos não treinados."""
        nprof = int(camadas.loc['Profunda','alvos_validos'])
        nest = int(camadas.loc['Profunda','estudos_alvo_valido'])
        return (f'Base: {len(dados)} registros e {len(estudos)} publicações.\n'
                f'Limiar {LIMITE} cm: {camadas.loc["Superficial","alvos_validos"]} superficiais, '
                f'{nprof} profundos em {nest} publicações e {camadas.loc["Transição","alvos_validos"]} de transição, com alvo numérico válido.\n'
                f'Folds diagnósticos ({len(folds)}): {folds.teste_profundo.min()}–{folds.teste_profundo.max()} registros por teste; '
                f'{folds.estudos_teste.min()}–{folds.estudos_teste.max()} publicações por teste.\n'
                'Viabilidade computacional preliminar: há grupos para validação, mas a concentração em poucos estudos pode distorcer os resultados. Não é prova de suficiência científica.\n'
                'Prioridades: confirmar arquivo e unidades, auditar dependência e duplicatas, discutir limiar, '
                'completude e viabilidade com especialista/professor antes de treinar. Nenhum resultado preditivo foi calculado.')

    conclusao = concluir_eda()
    print(conclusao)
    (PASTA/'eda_conclusao.txt').write_text(conclusao, encoding='utf-8')
    print('Pacote:', compactar_resultados(PASTA, eda=True))
    return ctx


def consolidar(ctx):
    """T05 e T14 — Consolidação da base analítica."""
    # Dependências explícitas das etapas anteriores.
    ALVO = ctx['ALVO']
    ARQUIVO_UNIDADES = ctx['ARQUIVO_UNIDADES']
    CAT = ctx['CAT']
    LIMIAR = ctx['LIMIAR']
    NUM = ctx['NUM']
    PREDITORES = ctx['PREDITORES']
    RESULTADOS = ctx['RESULTADOS']
    classificar_profundidade = ctx['classificar_profundidade']
    dados = ctx['dados']
    grupo = ctx['grupo']
    inf = ctx['inf']
    sup = ctx['sup']
    valores = ctx['valores']

    def validar_alvo():
        """Verifica a coerência da abundância corrigida sem inferir unidades."""
        a, f, c = (valores[k] for k in ['abundance_numeric', 'CF', ALVO])
        return a.ge(0) & f.gt(0) & c.ge(0) & np.isclose(c, a*f, rtol=1e-3, atol=0.01)


    def verificar_unidades():
        """Seleciona registros com unidade documentada quando o filtro está ativo."""
        if not ctx['USAR_FILTRO_UNIDADES']:
            return pd.Series(True, index=dados.index), 'operacional: CF válido, unidade não confirmada por ID'
        if not ARQUIVO_UNIDADES.exists():
            raise FileNotFoundError(f'Arquivo obrigatório: {ARQUIVO_UNIDADES}')
        u = pd.read_csv(ARQUIVO_UNIDADES, dtype=str)
        assert {'ID','unidade','fonte'}.issubset(u.columns) and u.ID.is_unique
        ok = u.unidade.eq('items/kg') & u.fonte.fillna('').str.strip().ne('')
        confirmados = dados.ID.astype(str).isin(u.loc[ok,'ID'])
        if not confirmados.any():
            raise ValueError('Nenhum registro com unidade items/kg documentada.')
        return confirmados, 'items/kg auditados por ID e fonte'


    def consolidar_base():
        """Aplica critérios explícitos e mantém o histórico de cada registro."""
        classe = classificar_profundidade(valores[sup], valores[inf], LIMIAR)
        unidade_ok, status = verificar_unidades()
        auditoria = pd.DataFrame({'ID': dados.ID, 'grupo': grupo, 'camada': classe,
            'alvo_consistente': validar_alvo(), 'unidade_elegivel': unidade_ok,
            'duplicata_sem_ID': dados.duplicated(subset=dados.columns.drop('ID')),
            'outlier_extremo': ctx['outlier_extremo']})
        elegivel = (auditoria.alvo_consistente & auditoria.unidade_elegivel & grupo.notna()
                    & classe.isin(['Superficial','Profunda']) & ~auditoria.duplicata_sem_ID)
        auditoria['excluido_por_outlier'] = elegivel & auditoria.outlier_extremo
        elegivel = elegivel & ~auditoria.outlier_extremo

        auditoria['excluido_por_publicacao'] = elegivel & grupo.isin(ctx['PUBLICACOES_EXCLUIDAS'])
        elegivel = elegivel & ~auditoria.excluido_por_publicacao

        auditoria['incluido'] = elegivel
        base = dados.loc[elegivel, ['ID']+PREDITORES].copy()
        base[NUM] = valores.loc[elegivel, NUM]
        for c in CAT:
            base[c] = base[c].astype(object).where(base[c].notna(), np.nan)
        # Tamanhos impossíveis são tratados como ausência, não como exclusão do alvo.
        invalidos = base[NUM[2]].le(0) | base[NUM[3]].le(0) | base[NUM[3]].lt(base[NUM[2]])
        base.loc[invalidos, NUM[2:4]] = np.nan
        base[ALVO] = valores.loc[elegivel, ALVO]
        base['grupo'], base['camada'] = grupo[elegivel], classe[elegivel]
        return base.reset_index(drop=True), auditoria, status

    base, auditoria_base, status_unidade = consolidar_base()
    X, Y, G = base[PREDITORES], base[ALVO], base.grupo
    print('Unidade:', status_unidade)
    print('Registros elegíveis excluídos por outlier extremo:', int(auditoria_base.excluido_por_outlier.sum()))
    print('Publicações excluídas:', ctx['PUBLICACOES_EXCLUIDAS'])
    print('Registros excluídos por publicação:', int(auditoria_base.excluido_por_publicacao.sum()))
    display(base.groupby('camada').agg(registros=('ID','size'), estudos=('grupo','nunique')))
    display((base.groupby('camada')[PREDITORES].count().div(base.groupby('camada').size(), axis=0)*100).T.round(1))
    auditoria_base.to_csv(RESULTADOS/'auditoria_base.csv', index=False)
    base[['ID','grupo','camada']].to_csv(RESULTADOS/'base_analitica_ids.csv', index=False)

    ctx.update({
        'G': G,
        'X': X,
        'Y': Y,
        'auditoria_base': auditoria_base,
        'base': base,
        'status_unidade': status_unidade,
    })
    return ctx


def definir_folds(ctx):
    """T09 e T14 — Folds externos e cenários de treino habilitados."""
    # Dependências explícitas das etapas anteriores.
    G = ctx['G']
    K_EXTERNO = ctx['K_EXTERNO']
    K_INTERNO = ctx['K_INTERNO']
    RESULTADOS = ctx['RESULTADOS']
    SEED = ctx['SEED']
    base = ctx['base']
    ativos = ctx['CENARIOS_ATIVOS']
    if not any(ativos[nome] for nome in 'ABC'):
        raise ValueError('Nenhum cenário habilitado em CENARIOS_ATIVOS.')

    def amostrar_por_estudo(indices, n, rng):
        """Seleciona registros sem reposição, priorizando
        a diversidade das publicações científicas."""

        indices = np.asarray(indices, dtype=int)

        if not 0 < n <= len(indices):
            raise ValueError('Quantidade inválida para amostragem.')

        grupos = G.iloc[indices].to_numpy()

        # Seleciona inicialmente um registro por publicação.
        representantes = np.array([
            rng.choice(indices[grupos == estudo])
            for estudo in pd.unique(grupos)
        ], dtype=int)

        # Caso existam mais publicações que vagas disponíveis.
        if len(representantes) >= n:
            return np.sort(
                rng.choice(representantes, n, replace=False)
            )

        # Completa a amostra com os registros restantes.
        restantes = np.setdiff1d(indices, representantes)

        complemento = rng.choice(
            restantes,
            n - len(representantes),
            replace=False
        )

        return np.sort(np.r_[representantes, complemento])

    # Marcos T09 e T14.

    def construir_cenarios():
        """Separa publicações e cria contextos A, B e C reproduzíveis."""
        profundos = base.index[base.camada.eq('Profunda')].to_numpy()
        splits, registros = [], []
        for fold, (_, pos) in enumerate(GroupKFold(K_EXTERNO).split(profundos, groups=G.iloc[profundos]), 1):
            teste = profundos[pos]
            livre = ~G.isin(G.iloc[teste])
            superficiais = base.index[
                livre & base.camada.eq('Superficial')
            ].to_numpy()

            profundos_treino = base.index[
                livre & base.camada.eq('Profunda')
            ].to_numpy()

            rng = np.random.default_rng(SEED + fold)

            # Cenário A: treinamento exclusivamente superficial.
            a = np.sort(superficiais)

            cenarios = {'A': a} if ativos['A'] else {}

            if ativos['B'] or ativos['C']:
                d = np.sort(profundos_treino)
                if ativos['B']:
                    b = np.sort(np.r_[a, d])
                    assert len(b) == len(a) + len(d)
                    cenarios['B'] = b
                if ativos['C']:
                    if not 0 < len(d) < len(a):
                        raise ValueError(f'Fold {fold}: cenário C exige menos profundas que superficiais, e pelo menos uma profunda.')
                    c_superficiais = amostrar_por_estudo(a, len(a) - len(d), rng)
                    c = np.sort(np.r_[c_superficiais, d])
                    assert len(c) == len(a)
                    cenarios['C'] = c

            for nome, treino in cenarios.items():
                assert not set(G.iloc[treino]) & set(G.iloc[teste])
                assert G.iloc[treino].nunique() >= K_INTERNO
                splits.append((fold, nome, treino, teste))
                for papel, idx in [('treino', treino), ('teste', teste)]:
                    registros.append(base.iloc[idx][['ID','grupo','camada']].assign(fold=fold, cenario=nome, papel=papel))
        aloc = pd.concat(registros, ignore_index=True)
        for nome in 'ABC':
            if ativos[nome]:
                ids_teste = aloc.loc[aloc.cenario.eq(nome) & aloc.papel.eq('teste'), 'ID']
                assert ids_teste.is_unique
                assert set(ids_teste) == set(base.iloc[profundos].ID)
        return splits, aloc

    splits, aloc = construir_cenarios()
    # Teste complementar apenas para o treino exclusivamente superficial.
    testes_superficiais = {}
    registros_superficiais = []
    for fold, cenario, treino, teste in splits:
        if cenario != 'A':
            continue
        indices = base.index[G.isin(G.iloc[teste]) & base.camada.eq('Superficial')].to_numpy()
        assert not set(G.iloc[treino]) & set(G.iloc[indices])
        assert not np.intersect1d(treino, indices).size
        assert not np.intersect1d(teste, indices).size
        testes_superficiais[fold] = indices
        registros_superficiais.append(base.iloc[indices][['ID','grupo','camada']].assign(fold=fold, cenario=cenario))
    aloc_superficial = (pd.concat(registros_superficiais, ignore_index=True) if registros_superficiais
                       else pd.DataFrame(columns=['ID','grupo','camada','fold','cenario']))
    assert aloc_superficial.ID.is_unique
    aloc_superficial.to_csv(RESULTADOS/'folds_superficiais_ids.csv', index=False)
    resumo_superficial = pd.DataFrame([
        {'fold':f, 'n_teste_superficial':len(idx), 'estudos':G.iloc[idx].nunique()}
        for f, idx in testes_superficiais.items()
    ], columns=['fold','n_teste_superficial','estudos'])
    resumo_superficial.to_csv(RESULTADOS/'resumo_folds_superficiais.csv', index=False)
    resumo_folds = aloc.groupby(['fold','cenario','papel']).agg(n=('ID','size'), estudos=('grupo','nunique'), profundos=('camada',lambda s:s.eq('Profunda').sum())).reset_index()
    display(resumo_folds)
    if not resumo_superficial.empty:
        print('Teste complementar superficial (mesmas publicações reservadas):')
        display(resumo_superficial)
    aloc.to_csv(RESULTADOS/'folds_ids.csv', index=False)
    resumo_folds.to_csv(RESULTADOS/'resumo_folds.csv', index=False)

    ctx.update({
        'aloc': aloc,
        'resumo_folds': resumo_folds,
        'splits': splits,
        'testes_superficiais': testes_superficiais,
    })
    return ctx
