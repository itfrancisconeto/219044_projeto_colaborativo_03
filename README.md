# Projeto Final — Disciplina 219044 | Microplásticos no solo

**Programa:** Pós-Graduação em Modelagem Computacional — Universidade Federal de Juiz de Fora (UFJF)  
**Equipe:** Francisco Dias, Gustavo Pimentel e Tiago Ribeiro  
**Professor:** Dr. Leonardo Goliatt  
**Tema:** generalização da predição da abundância de microplásticos no solo por profundidade  
**Estado atual:** pipeline tradicional validado em CPU; avaliação do modelo fundacional pendente (08/12/2026).

Este documento está dividido em duas partes: a descrição científica e metodológica do projeto e as instruções para reproduzir os experimentos em um ambiente Docker local, utilizando Jupyter Notebook.

---

## Parte I — Descrição científica e metodológica do projeto

### 1. Contexto e motivação

O projeto final da disciplina propõe uma investigação original com dados tabulares, modelos modernos de aprendizado de máquina, avaliação rigorosa e código reproduzível. O trabalho deve incluir modelos tradicionais otimizados, um modelo fundacional tabular, interpretação dos resultados e documentação baseada nos princípios FAIR.

O trabalho utiliza o conjunto de dados *A global dataset of soil microplastics (2005–2026)*, disponibilizado por Wu et al. (2026) no Zenodo. A base reúne informações sobre a abundância de microplásticos no solo, a profundidade de amostragem, o uso do solo e os procedimentos analíticos. O estudo investiga a capacidade de generalização dos modelos de aprendizado de máquina para camadas mais profundas do solo, diante da disponibilidade desigual de amostras em diferentes profundidades.

A contribuição pretendida não consiste em desenvolver um novo algoritmo, mas em avaliar, sob condições controladas, a capacidade de modelos tradicionais e fundacionais de generalizar para camadas do solo e publicações não representadas no treinamento.

### 2. Lacuna científica

A proposta parte de uma limitação explicitamente reconhecida pelos responsáveis pelo conjunto de dados:

**Wu, P. et al. (2026).** *A global dataset of soil microplastics (2005–2026).* Earth System Science Data Discussions. Preprint, discussão iniciada em 24 de setembro de 2026. DOI: [10.5194/essd-2026-536](https://doi.org/10.5194/essd-2026-536).

**Localização da lacuna:** seção 5 — *Limitations*, página 16, linhas 360–364 do PDF. [Consultar a página 16 do preprint](https://essd.copernicus.org/preprints/essd-2026-536/essd-2026-536.pdf#page=16).

Os autores explicam que a subdivisão dos registros por profundidade, uso do solo e método de quantificação produz categorias com tamanhos amostrais insuficientes e desiguais, sobretudo nas camadas mais profundas. Por esse motivo, não realizaram análises sistemáticas estratificadas por profundidade nos resultados principais. O trecho que sintetiza a limitação é:

> Therefore, sampling depth was treated as an uncertainty factor rather than explicitly modelled in the main abundance analyses.

**Tradução livre:** Portanto, a profundidade de amostragem foi tratada como um fator de incerteza, em vez de ser explicitamente modelada nas principais análises de abundância.

A partir dessa limitação, propomos avaliar se modelos treinados apenas com amostras superficiais conseguem realizar previsões úteis em camadas mais profundas e se a inclusão de exemplos profundos modifica seu desempenho. A comparação inclui modelos fundacionais tabulares, cujo comportamento nessa tarefa é de interesse computacional.

O preprint sustenta a motivação da pesquisa, mas não recomenda diretamente o TabPFN nem demonstra que a nossa abordagem seja inédita. A validação da lacuna na literatura mais ampla e a aprovação da proposta pelo professor e pelo especialista permanecem necessárias.

### 3. Pergunta de pesquisa, hipótese e objetivo

**Pergunta de pesquisa:** Em que medida modelos tradicionais e fundacionais treinados com amostras superficiais conseguem prever a abundância de microplásticos em camadas mais profundas de estudos não vistos?

**Research question:** How well can traditional and foundation models trained on shallow soil samples predict microplastic abundance in deeper layers from unseen studies?

**Hipótese:** Modelos fundacionais podem apresentar menor erro que modelos tradicionais otimizados ao prever abundância em camadas profundas sem exemplos profundos no treinamento.

**Hypothesis:** Foundation models may produce lower prediction errors than optimized traditional models when predicting microplastic abundance in deeper soil layers without deep-soil samples in the training data.

**Objetivo:** comparar o desempenho dos modelos em amostras profundas de publicações excluídas do treinamento e investigar a contribuição da inclusão de amostras profundas, controlando também a quantidade de registros de treino.

A avaliação principal corresponde ao cenário A, com treinamento exclusivamente superficial. Os cenários B e C são comparações complementares. A hipótese não pressupõe superioridade do modelo fundacional: resultados negativos ou insuficientes também são informativos. As previsões dizem respeito à abundância reportada e corrigida na base, não à contaminação real de um local nem à causalidade do transporte vertical.

### 4. Fonte e características dos dados

| Característica | Descrição |
|---|---|
| Dataset | *A global dataset of soil microplastics (2005–2026)* |
| Autores | Wu et al. (2026) |
| Repositório | Zenodo, versão v1, publicada em 23/06/2026 |
| DOI dos dados | [10.5281/zenodo.20806151](https://doi.org/10.5281/zenodo.20806151) |
| Licença dos dados | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Formato | Excel (.xlsx), duas abas relacionadas pelo campo `ID` |
| Registros originais | 6.197 |
| Locais e países | 4.901 locais, 49 países, conforme documentação da fonte |
| Publicações primárias | 297, conforme preprint e agrupamento da planilha analisada |
| Aba `information` | 32 colunas; fonte das variáveis para os experimentos |
| Aba `characteristics` | 28 colunas; auditada por ID, sem uso como preditor |

Arquivo esperado: `data/A global dataset of soil microplastics (2005-2026).xlsx`.

Os números da base analítica e resultados abaixo referem-se à cópia efetivamente utilizada pela equipe. O pipeline registra MD5 e SHA-256 e não bloqueia a execução por divergência em relação ao MD5 publicado. Os hashes não coincidiram na execução de referência; a identidade binária com a cópia pública não foi demonstrada. Para reproduzir exatamente a execução, utilize a mesma cópia da equipe e confira `results/metadados.json`. A versão pública pode produzir resultados diferentes; não se deve alterar a fonte para forçar coincidência.

#### 4.1. Variável-alvo

O alvo operacional é `abundance_corrected`, a abundância corrigida pelos autores para harmonizar diferentes faixas de tamanho de partículas (Wu et al., 2026, seção 3.3, pp. 7–8).

São exigidos valores finitos e não negativos de abundância original e corrigida, fator de correção `CF` positivo e consistência numérica entre `abundance_corrected` e `abundance_numeric × CF`.

**Limitação das unidades:** o preprint (seção 2.2, pp. 4–5) informa que medições em massa foram preservadas na compilação e não convertidas em contagem de partículas. O Excel não identifica a unidade por linha. Um CF válido é um critério operacional, não prova de homogeneidade das unidades. Portanto, os erros são apresentados na escala numérica original da abundância corrigida, sem afirmar que todas as observações estão em itens/kg. Para uma conclusão científica definitiva, é necessária a auditoria das unidades.

O código aceita opcionalmente `data/unidades_confirmadas.csv`, com as colunas `ID,unidade,fonte`, IDs únicos, fonte não vazia e unidade exatamente `items/kg`. Com esse arquivo, a análise é restrita aos registros confirmados. Não criar confirmações artificiais: a auditoria deve ser baseada nos estudos de origem ou em esclarecimento dos autores. A execução de referência utilizou o critério operacional, sem essa restrição.

#### 4.2. Preditores

| Nome original | Tipo | Significado |
|---|---|---|
| `Land use` | Categórico | Uso do solo |
| `Sample pretreatment` | Categórico | Pré-tratamento da amostra |
| `Identification and Quantification of MPs` | Categórico | Método de identificação e quantificação |
| `Upper depth (cm)` | Numérico | Limite superior da amostragem, em cm |
| `Lower depth (cm)` | Numérico | Limite inferior da amostragem, em cm |
| `Size min(μm)` | Numérico | Limite mínimo de tamanho, em µm |
| `Size max(μm)` | Numérico | Limite máximo de tamanho, em µm |

As coordenadas são utilizadas somente para diagnóstico espacial. As propriedades físico-químicas do solo foram excluídas dos preditores devido à baixa completude. Também não são utilizados ID, bibliografia, abundância original, CF ou atributos de composição obtidos após a medição. Os limites de tamanho precisam representar informações do protocolo disponíveis no momento da predição; sua interpretação prospectiva deve ser confirmada com o especialista. Como o alvo já incorpora uma correção dependente do tamanho, a associação preditiva não deve ser interpretada como causal.

#### 4.3. Recorte de profundidade e elegibilidade

Foram avaliados os limiares de 10, 15, 20, 30, 40 e 50 cm na EDA. Adotou-se 20 cm como limite operacional, considerando a disponibilidade de amostras e publicações e sem otimizar o limiar pelo desempenho dos modelos. Não se trata de uma classificação universal de horizontes pedológicos.

- Superficial: intervalo inteiro até 20 cm (limite inferior ≤ 20 cm).
- Profunda: intervalo inteiro a partir de 20 cm (limite superior ≥ 20 cm).
- Transição: intervalo que cruza o limiar, por exemplo, 10–30 cm; excluído da análise final.
- Intervalos pontuais, ausentes ou inválidos são excluídos. Profundidades não são imputadas.

Duas repetições exatas dos campos, desconsiderando o ID, foram colapsadas e registradas para auditoria; podem representar réplicas e precisam de revisão científica. Não são excluídos valores extremos pela magnitude da abundância.

| Base analítica de referência | Registros | Publicações |
|---|---:|---:|
| Superficial | 4.409 | 238 |
| Profunda | 528 | 36 |
| Total | 4.937 | 240 distintas |

Uma publicação pode ter registros em ambas as camadas. As publicações são unidades de agrupamento aproximadas; a independência de campanhas entre publicações diferentes não está assegurada.

### 5. Desenho experimental e estratégias de aprendizado de máquina

#### 5.1. Cenários comparativos e validação

| Cenário | Treinamento | Finalidade |
|---|---|---|
| A | Apenas amostras superficiais | Avaliar generalização vertical sem exemplos profundos |
| B | Amostras superficiais e profundas | Avaliar desempenho com exemplos profundos disponíveis |
| C | Mesmo número de registros de A, substituindo parte dos superficiais pelos profundos de B | Controlar o volume de treino ao investigar a contribuição de exemplos profundos |

Todos os cenários utilizam exatamente os mesmos registros profundos de teste em cada fold. Os grupos de publicações de teste não participam do treinamento nem do ajuste de hiperparâmetros. A seleção de registros de C usa semente fixa, sem consultar o alvo.

Foram adotados três folds externos agrupados por publicação (`GroupKFold`) após diagnóstico da concentração de registros profundos em poucas publicações; cinco folds produziam um teste dominado por um único estudo. Dois folds internos, também agrupados, são usados na busca de hiperparâmetros. A semente é 42.

| Fold | Treino A | Treino B | Treino C | Teste profundo | Publicações de teste |
|---|---:|---:|---:|---:|---:|
| 1 | 4.286 | 4.638 | 4.286 | 176 | 9 |
| 2 | 4.188 | 4.540 | 4.188 | 176 | 13 |
| 3 | 4.176 | 4.528 | 4.176 | 176 | 14 |

O código salva IDs e alocações em `results/folds_ids.csv` e os tamanhos em `results/resumo_folds.csv`. A configuração definitiva está na seção 13; os folds exploratórios da seção 9 não são usados no treinamento final.

#### 5.2. Pré-processamento e prevenção de vazamento

O `Pipeline` do scikit-learn aplica imputação pela mediana aos atributos numéricos, padronização (`StandardScaler`), categoria explícita de ausência e codificação one-hot aos categóricos (frequência mínima 5 e tratamento de categorias desconhecidas). O pré-processamento é ajustado apenas no treinamento de cada divisão interna ou externa, não na base completa.

Devido à assimetria do alvo, os regressores ajustados utilizam `log1p(y)` durante o treino e `expm1` para retornar à escala original, com limite inferior zero. As métricas e a busca de hiperparâmetros utilizam a escala original corrigida. A mediana é calculada diretamente na escala original. A transformação não garante melhor previsão e pode amplificar erros na inversão, como observado na MLP.

#### 5.3. Modelos e otimização

| Modelo | Configuração / hiperparâmetros investigados |
|---|---|
| Mediana (`DummyRegressor`) | Referência estatística simples |
| Random Forest | 100 árvores; `min_samples_leaf`: 2 ou 8 |
| XGBoost | 100 estimadores; learning rate 0,08; `max_depth`: 3 ou 6 |
| LightGBM | 100 estimadores; learning rate 0,08; `num_leaves`: 15 ou 31 |
| CatBoost | 100 iterações; learning rate 0,08; `depth`: 4 ou 6 |
| MLP | Até 250 iterações; `hidden_layer_sizes`: (32,) ou (64, 32) |
| TabPFN v2 | Versão 2.0.9; CPU; 4 estimadores; contexto integral; sem fine-tuning |

Cada baseline tradicional é otimizado por `GridSearchCV`, com duas configurações, dois folds internos e refit no conjunto externo de treinamento. A métrica de seleção é o MAE. O TabPFN é um modelo pré-treinado, utilizado por aprendizado em contexto, sem busca de hiperparâmetros nesta configuração. O contexto contém os mesmos registros de treinamento dos demais modelos.

Referência do modelo fundacional: Hollmann, N. et al. (2025). *Accurate predictions on small data with a tabular foundation model*. Nature, 637, 319–326. [DOI: 10.1038/s41586-024-08328-6](https://doi.org/10.1038/s41586-024-08328-6).

#### 5.4. Avaliação, interpretabilidade e custo computacional

A métrica principal é o MAE (erro absoluto médio). São apresentados também RMSE, R² e MAE por publicação, além de média e dispersão entre folds. O MAE por publicação dá peso igual às publicações na agregação correspondente. As diferenças entre cenários e modelos são avaliadas de forma pareada e descritiva; não é aplicado teste t ingênuo a folds dependentes. Ausência de diferença não demonstra equivalência. Não selecionar retrospectivamente um vencedor no teste para sustentar superioridade confirmatória.

A interpretação é realizada para o Random Forest previamente escolhido nos cenários A e B: importância por permutação agrupada dos atributos, três repetições, e sensibilidade com alteração conjunta dos limites de profundidade (20–30 e 30–40 cm quando observados no treino B). As respostas do modelo não provam causalidade nem representam validação de um mecanismo físico.

São registrados o tempo de ajuste (incluindo busca e refit), o tempo de predição, RSS antes e depois da execução (não o pico), versões, parâmetros, hardware, número de ajustes, previsões e falhas. O orçamento computacional é parte da comparação, conforme slide 13.

### 6. Organização do código e rastreabilidade do notebook

```text
projeto-final-disciplina-219044/
├── README.md
├── requirements.txt
├── .gitignore
├── read_data.py
├── run_models.py
├── analyze_results.py
├── data/
├── notebooks/
│   └── Microplasticos_Solo_Experimentos_Profundidade_CPU.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── dados.py
│   ├── modelos.py
│   └── analise.py
├── results/
└── tests/
    └── test_pipeline.py
```

O notebook utiliza as mesmas funções dos scripts, centralizadas em `src/`. O código é organizado por responsabilidades, com funções pequenas, docstrings e comentários. A divisão em cinco diretórios foi preservada. Não é necessário executar os três scripts separadamente para utilizar o notebook.

A tabela indica a seção do notebook, a estratégia aplicada, a função correspondente e a página do material **[219044] Projeto Final — Disciplina 219044.pdf**. As páginas citadas são as dos slides do professor, e não do preprint.

| Seção | Estratégia e implementação | Slides |
|---|---|---|
| Introdução | Problema, lacuna, pergunta e hipótese | 5, 9–11, 21 |
| Preparação / 0 | Localização da raiz, ambiente CPU, sementes, dependências e parâmetros: `config.criar_contexto` | 11, 13, 17–18 |
| 1 | Proveniência, licença, DOI, importação e hashes: `dados.importar` | 6, 9, 17–18 |
| 2 | Dimensões, tipos, unicidade e correspondência de IDs das abas: `dados.auditar_estrutura` | 6, 11, 17–18 |
| 3 | Ausências, duplicatas e valores inválidos: `dados.diagnosticar` | 6, 11, 20 |
| 4 | Dicionário, alvo e preditores candidatos: `dados.documentar_variaveis` | 6, 9–11, 17–18, 20 |
| 5 | Agrupamento bibliográfico, cobertura espacial e temporal: `dados.agrupar_estudos` | 6, 10–11, 13, 20 |
| 6 | Estatísticas descritivas, distribuição e extremos do alvo: `dados.analisar_alvo` | 6, 11, 14 |
| 7 | Intervalos de profundidade e disponibilidade por limiar: `dados.analisar_profundidade` | 5–6, 10–11, 15, 21 |
| 8 | Completude, métodos e viabilidade por camada: `dados.analisar_camadas` | 6, 10–11, 15, 19 |
| 9 | Diagnóstico preliminar dos folds: `dados.validacao_preliminar` | 10–13, 15, 20–21 |
| 10 | Exportação da EDA, metadados e princípios FAIR: `dados.exportar_eda` | 6, 17–19, 24 |
| 11 | Checklist da EDA, especialista e decisão preliminar: `dados.concluir_eda` | 5–24 |
| 12 | Consolidação do alvo, atributos e critérios de inclusão: `dados.consolidar` | 6, 9–11, 13, 17–18, 20 |
| 13 | Três cenários e folds finais sem sobreposição de grupos: `dados.definir_folds` | 10–13, 20–21 |
| 14 | Pipelines, modelos e grades de busca: `modelos.preparar_modelos` | 11–13, 17 |
| 15 | Otimização interna, avaliação externa, métricas e custos: `modelos.treinar` | 11–14, 20 |
| 16 | Médias, dispersão e comparações: `analise.resumir` | 14, 19, 24 |
| 16.1 | Comparação por publicação e gráfico complementar: `analise.comparar_publicacoes` | 14, 19 |
| 17 | Permutação agrupada e sensibilidade do RF: `modelos.interpretar` | 15 |
| 18 | Metadados, versões, resultados e pacote de reprodução: `analise.exportar` | 13, 17–19 |
| 19 | Matriz final de rastreabilidade e pendências | 5–24 |

### 7. Resultados preliminares e estado da execução local

A execução no Docker da equipe, com o TabPFN temporariamente desabilitado, concluiu 54 avaliações externas (cinco modelos tradicionais e mediana × três cenários × três folds), 9.504 previsões e nenhuma falha registrada. As previsões correspondem a 528 amostras profundas distintas, avaliadas repetidamente por modelos e cenários. O pacote foi gerado em 08/12/2026.

MAE médio dos três folds, na escala original da abundância corrigida (menor é melhor):

| Modelo | A | B | C |
|---|---:|---:|---:|
| Mediana | 14.749,07 | 14.742,34 | 14.740,17 |
| RF | 14.907,59 | 15.174,42 | 15.067,91 |
| XGBoost | 14.974,01 | 14.874,39 | 15.135,86 |
| LightGBM | 14.720,96 | 15.187,50 | 15.256,36 |
| CatBoost | 14.807,21 | 14.655,83 | 14.655,25 |
| MLP | 7,94 × 10¹⁴ | 69.787,03 | 20.849,62 |
| TabPFN v2 | Pendente | Pendente | Pendente |

Os modelos tradicionais apresentaram desempenho limitado; todos tiveram R² médio negativo nos três cenários. Os ganhos sobre a mediana foram pequenos e a inclusão de amostras profundas não produziu melhora uniforme. A MLP apresentou forte instabilidade na extrapolação e atingiu seu limite de iterações em alguns ajustes. Essas previsões foram preservadas, sem exclusão retrospectiva. Na análise de sensibilidade, as medianas previstas pelo RF do cenário A foram iguais nos dois intervalos profundos avaliados, compatível com a limitação de extrapolação de árvores.

A hipótese relativa ao modelo fundacional ainda não pode ser avaliada. Não há resultado de TabPFN a ser reportado como concluído. As tabelas completas e os dados de apoio estão em `results/`, quando versionados ou gerados pela execução.

#### 7.1. Limitação de memória do TabPFN em CPU

A versão 2.0.9 está configurada para execução exclusivamente na CPU, quatro estimadores e contexto integral, com `ignore_pretraining_limits=True`. Esse parâmetro permite ultrapassar a restrição padrão para contextos grandes na CPU; não reduz o custo de memória.

No ambiente local de referência (Linux, Docker, Python 3.12.16, scikit-learn 1.6.1, 8 CPUs lógicas e 19,35 GiB de RAM), o kernel do Jupyter foi encerrado ao iniciar a avaliação do TabPFN no primeiro fold do cenário A, com 4.286 registros de treino. O Linux registrou `Out of memory: Killed process ... (python)` no `dmesg`. Antes disso, outros processos também foram encerrados pelo sistema. Após a falha, aproximadamente 13 dos 15 GiB de swap estavam ocupados. Não havia limite explícito de memória do Docker.

Trata-se de uma limitação de recursos confirmada, e não de um erro comprovado nos dados ou nas métricas. Essa execução não estabelece uma quantidade mínima universal de RAM para o TabPFN, nem mede seu pico de memória. A execução completa exige memória disponível suficiente ou ajustes de configuração validados. A estratégia futura é investigar economia de memória, execução isolada e retomada por checkpoints antes de reduzir o contexto ou o número de estimadores. Essas melhorias ainda não foram implementadas como mecanismo de retomada: os CSVs são gravados progressivamente, mas repetir o treinamento pode sobrescrevê-los.

O parâmetro `executar_tabpfn=False` permite reproduzir o pipeline tradicional funcional e é a configuração recomendada nesta etapa para máquinas com recursos semelhantes. A execução completa, com `True`, é experimental até resolver o problema de memória. Não há substituição por resultados simulados.

### 8. FAIR e requisitos pendentes

| Princípio | Aplicação no projeto | Evidência |
|---|---|---|
| F — Findable (Localizável) | DOI, versão, fonte e identificação da cópia dos dados | README, `eda_metadados.json`, `metadados.json` |
| A — Accessible (Acessível) | Link de origem, instruções de acesso, ambiente Docker e passos de reprodução | Este README; acesso ao GitHub conforme permissões |
| I — Interoperable (Interoperável) | CSV, JSON, dicionário, unidades explicitadas quando conhecidas, IDs consistentes | `dicionario.csv`, `eda_dicionario_information.csv`, `folds_ids.csv` |
| R — Reusable (Reutilizável) | Licença da base, dependências, sementes, critérios, alocações e código modular testável | `requirements.txt`, `src/`, `tests/`, metadados e resultados |

A licença dos dados não se estende automaticamente ao nosso código nem aos pesos do modelo fundacional. A licença do código e o depósito definitivo com DOI permanecem pendentes. A redistribuição de dados de origem ou derivados deve respeitar as condições de reutilização e a atribuição; o Excel não é versionado por padrão.

O especialista candidato indicado no notebook é Yang Su (École Normale Supérieure-PSL, França), coautor e correspondente do preprint. Contato institucional informado na página 1: `yang.su@ens.fr`. Ainda não há confirmação de convite ou participação. Os três checkpoints do professor (pp. 7–9) abrangem validação da proposta, avaliação de resultados preliminares e revisão do manuscrito; a aprovação docente, a auditoria das unidades, a interpretação científica, a execução do TabPFN e o artigo final em inglês com CRediT continuam pendentes. A proposta executiva deve ter uma a duas páginas e a entrega final deve incluir manuscrito e repositório reproduzível.

---

## Parte II — Guia de reprodução local com Docker e Jupyter Notebook

### 9. Pré-requisitos e convenções

O procedimento foi preparado para Linux, com Git, Docker Engine, acesso à internet e permissão de acesso ao repositório GitHub. Utilize uma máquina com espaço em disco para as dependências (incluindo PyTorch), dados e resultados. A GPU não é necessária para os baselines. O TabPFN completo em CPU requer recursos adicionais, conforme seção 7.1.

Todos os comandos identificados como **Linux** são executados no terminal da máquina hospedeira, fora do Docker. Os identificados como **container** são executados no shell do Docker. A pasta local é montada no container por *bind mount*: mudanças em código e resultados aparecem em ambos, mas as bibliotecas Python são instaladas somente no container.

Se Git ou Docker ainda não estiverem instalados, consulte [Git](https://git-scm.com/download/linux) e [Docker Engine](https://docs.docker.com/engine/install/). Em Ubuntu/Debian, por exemplo, uma instalação via pacotes da distribuição é possível com `sudo apt-get update` e `sudo apt-get install -y git docker.io curl`, se compatível com a política da máquina. Não reinstale Docker se já estiver configurado. A conta deve ter permissão de usar o daemon (o grupo docker concede privilégios equivalentes a root; siga a política local).

**Linux — verificar o ambiente:**

```bash
git --version
docker --version
docker info
```

### 10. Clonar o repositório e obter os dados

**Linux:** escolha o diretório onde deseja guardar o projeto. Não é necessário utilizar o caminho pessoal de nenhum membro da equipe.

```bash
mkdir -p ~/Projects
cd ~/Projects
git clone https://github.com/itfrancisconeto/projeto-final-disciplina-219044.git
cd projeto-final-disciplina-219044
```

Se o repositório estiver privado, solicite acesso à equipe e utilize a autenticação autorizada do GitHub (por exemplo, credencial HTTPS ou SSH já configurado). Não coloque tokens em comandos armazenados no README, nem em arquivos versionados.

Para reproduzir um estado específico, faça checkout da tag ou do commit divulgado pela equipe, após confirmar sua existência. A tag proposta para a versão validada dos baselines é `v0.1-cpu-baselines` (publicação ainda a confirmar). Registre o commit efetivo:

```bash
git rev-parse HEAD
git status
```

**Linux — obter a planilha:** acesse [Zenodo — versão v1](https://zenodo.org/records/20806151) e baixe o Excel. Se já tiver o arquivo na pasta Downloads, copie-o:

```bash
mkdir -p data results
cp "$HOME/Downloads/A global dataset of soil microplastics (2005-2026).xlsx" data/
ls -lh data/
sha256sum "data/A global dataset of soil microplastics (2005-2026).xlsx"
```

Alternativamente, para baixar diretamente na raiz do projeto com `curl`:

```bash
curl -fL --retry 3 \
  'https://zenodo.org/records/20806151/files/A%20global%20dataset%20of%20soil%20microplastics%20%282005-2026%29.xlsx?download=1' \
  -o 'data/A global dataset of soil microplastics (2005-2026).xlsx'
```

Não substitua a cópia de referência sem intenção. O arquivo obtido deve manter exatamente o nome esperado pelo código. O download manual é suficiente; não existe dependência de APIs externas durante o processamento da planilha. Os pesos do TabPFN, quando utilizado, são uma dependência separada.

### 11. Criar o container Docker

A equipe utiliza a imagem `python:3.12-slim`, uma pasta local montada em `/workspace/projeto-final-disciplina-219044` e um container denominado `projeto-219044`. Para uma nova instalação, recomenda-se publicar a porta 8889 apenas no endereço de loopback, para não interferir em outros serviços Jupyter na porta 8888 e não expor o servidor à rede externa.

**Linux — criar o container uma única vez, a partir da raiz do projeto:**

```bash
PASTA="$(pwd -P)"
docker run -dit \
  --name projeto-219044 \
  --mount "type=bind,source=$PASTA,target=/workspace/projeto-final-disciplina-219044" \
  -w /workspace/projeto-final-disciplina-219044 \
  -p 127.0.0.1:8889:8889 \
  python:3.12-slim bash
```

A publicação da porta é uma facilidade para novas instalações; a configuração original da equipe não publicava essa porta e utiliza o IP interno do Docker. Se a porta 8889 já estiver ocupada, escolha outra porta **do host**, por exemplo `-p 127.0.0.1:8890:8889`, e use `localhost:8890` no navegador. A porta interna permanece 8889.

**Linux — se o container já existir, não o recrie:**

```bash
docker start projeto-219044
docker ps --filter name=projeto-219044
docker port projeto-219044
```

A criação ocorre uma única vez; `docker start` basta após uma parada. Para verificar o caminho do volume montado:

```bash
docker inspect -f '{{range .Mounts}}{{println .Source "->" .Destination}}{{end}}' projeto-219044
```

### 12. Instalar dependências exclusivamente dentro do Docker

A imagem slim não inclui necessariamente a biblioteca OpenMP usada pelo LightGBM. A instalação de `libgomp1` evita o erro `libgomp.so.1: cannot open shared object file` observado nos testes da equipe.

**Linux — entrar como root apenas para instalação:**

```bash
docker exec -it -u root projeto-219044 bash
```

**Container — executar:**

```bash
cd /workspace/projeto-final-disciplina-219044
apt-get update
apt-get install -y --no-install-recommends libgomp1
python -m pip install -r requirements.txt
python -m pip install notebook
python -m pip check
python --version
exit
```

O `requirements.txt` fixa scikit-learn 1.6.1, TabPFN 2.0.9, XGBoost 3.1.3, LightGBM 4.6.0 e CatBoost 1.2.8; outras dependências possuem intervalos ou mínimos de versão. O pacote `notebook` é instalado separadamente para a interface Jupyter. As versões efetivas dos modelos são registradas nos resultados; a imagem Python e dependências não totalmente fixadas podem variar com o tempo. Para auditoria adicional do ambiente, execute `docker exec projeto-219044 python -m pip freeze` no host. Não é necessário atualizar pip apenas por causa de um aviso de nova versão.

Os pacotes permanecem no container ao pará-lo e reiniciá-lo. Se o container for removido e recriado, reinstale as dependências; o código e os resultados armazenados no bind mount permanecem no host. Não é necessário instalar os pacotes Python no Linux hospedeiro.

### 13. Executar os testes automatizados

**Linux — entrar no container com o UID/GID do usuário local para evitar arquivos de resultados pertencentes ao root:**

```bash
docker exec -it \
  -u "$(id -u):$(id -g)" \
  -e HOME=/tmp/projeto-home \
  -e MPLCONFIGDIR=/tmp/projeto-home/matplotlib \
  -e CUDA_VISIBLE_DEVICES='' \
  projeto-219044 bash
```

**Container:**

```bash
mkdir -p "$HOME" "$MPLCONFIGDIR"
cd /workspace/projeto-final-disciplina-219044
python -m unittest discover -s tests -v
```

Os quatro testes automatizados verificam invariantes do pipeline com pequenos dados artificiais, sem gerar resultados científicos. O resultado esperado é `Ran 4 tests` e `OK`. Os testes não certificam a execução real do TabPFN nem a adequação científica das unidades. A mensagem `I have no name!` pode aparecer porque o UID numérico não possui entrada em `/etc/passwd`; não impede a execução. O diretório HOME explícito e `MPLCONFIGDIR` gravável evitam os avisos de permissão observados anteriormente.

### 14. Iniciar o Jupyter Notebook

**Container — continuar no mesmo shell da seção 13:**

```bash
jupyter notebook --ip=0.0.0.0 --port=8889 --no-browser
```

Mantenha esse terminal aberto enquanto utilizar o Jupyter. O servidor apresenta uma URL com `token=`. Em uma nova instalação com a porta publicada conforme seção 11, acesse no navegador do Linux:

- http://localhost:8889 (ou a porta de host alternativa que escolheu).

Cole o token gerado na tela de login; não o compartilhe nem o registre no GitHub. Se precisar recuperar o endereço, abra **outro terminal Linux** e execute:

```bash
docker exec \
  -u "$(id -u):$(id -g)" \
  -e HOME=/tmp/projeto-home \
  projeto-219044 jupyter server list
```

**Para o container original da equipe, sem porta publicada:** no Linux com Docker Engine nativo e rede bridge acessível, obtenha o IP:

```bash
docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' projeto-219044
```

Se o IP retornado for `172.17.0.2`, acesse `http://172.17.0.2:8889`. Esse endereço é apenas um exemplo e pode mudar. O acesso direto à rede do container pode não funcionar em Docker Desktop ou em outros ambientes; para novas instalações, utilize a publicação de porta em loopback. Não desabilite a autenticação do Jupyter.

### 15. Abrir e executar o notebook

Na interface Jupyter, abra `notebooks/Microplasticos_Solo_Experimentos_Profundidade_CPU.ipynb`. Selecione o kernel Python 3 (ipykernel). O notebook localiza automaticamente a raiz e utiliza os módulos `src/`. Caso apareça `Not Trusted`, não confunda com falha do kernel: confie somente em notebooks cujo código e origem foram verificados.

#### 15.1. Reproduzir a versão funcional — sem TabPFN

Na seção **0. Ambiente e configuração**, confirme a seguinte chamada (se estiver diferente, altere somente a última linha):

```python
from src.config import criar_contexto
from src import dados, modelos, analise

ctx = criar_contexto(RAIZ, executar_tabpfn=False)
```

Essa opção não altera os dados, os folds, os hiperparâmetros dos modelos tradicionais nem as métricas. Apenas desativa o TabPFN. No notebook migrado original o padrão de `criar_contexto` era `True`; a configuração explícita `False` evita a execução acidental do modelo que provocou OOM.

Antes de repetir uma execução, preserve externamente os ZIPs ou os arquivos anteriores se precisar compará-los; o pipeline atual sobrescreve as saídas. No menu do Jupyter, selecione **Kernel → Restart Kernel and Run All Cells** (ou opção equivalente). Execute todas as células em ordem e salve o notebook.

Ao concluir, espere 54 avaliações externas, 9.504 previsões e `falhas.csv` sem linhas de erro para a mesma cópia dos dados, com os mesmos critérios e contexto. Outros arquivos ou auditorias de unidades podem alterar essas contagens. Confirme no `metadados.json` que `tabpfn_solicitado` é `false`. Não interprete a execução como conclusão da comparação fundacional.

#### 15.2. Execução completa com TabPFN — pendente de viabilidade

Apenas quando houver condições adequadas de memória, altere para:

```python
ctx = criar_contexto(RAIZ, executar_tabpfn=True)
```

O primeiro uso pode baixar os pesos do modelo. Consulte [Prior-Labs/TabPFN-v2-reg](https://huggingface.co/Prior-Labs/TabPFN-v2-reg) e as condições de acesso e licença. Se a versão/pesos exigirem autenticação, autentique-se no ambiente do usuário que executará o Jupyter, nunca grave credenciais no repositório. Por exemplo, após verificar o CLI instalado, `hf auth login` permite autenticação interativa quando necessário; não é uma etapa necessária para os baselines.

Monitore a memória em outro terminal Linux:

```bash
free -h
docker stats projeto-219044
```

Para investigar eventual encerramento do kernel, após a falha:

```bash
sudo dmesg -T | grep -iE 'out of memory|oom|killed process' | tail -20
docker inspect -f 'Memory={{.HostConfig.Memory}} MemorySwap={{.HostConfig.MemorySwap}}' projeto-219044
```

Não repita a configuração completa indiscriminadamente em uma máquina de 19 GiB, pois a falta de memória pode afetar outros processos do host. Uma interrupção pelo sistema operacional pode não ser registrada como exceção no `falhas.csv`. O contexto integral com quatro estimadores e CPU permanece como configuração científica de referência ainda não executada com sucesso.

### 16. Execução alternativa por scripts (opcional)

O notebook é suficiente para executar todas as etapas. Caso prefira executar pelo terminal, interrompa o Jupyter se necessário e utilize o shell não-root da seção 13, na raiz do projeto dentro do container.

```bash
python read_data.py
```

O comando executa EDA, consolidação e folds. Para reproduzir os baselines, **não** utilize `python run_models.py` sem configuração, pois o contexto padrão habilita o TabPFN. Utilize a interface Python já disponível, sem modificar os scripts:

```bash
python -c "from src.config import criar_contexto; from run_models import executar; executar(criar_contexto(executar_tabpfn=False))"
python analyze_results.py
```

`run_models.executar` reconstrói a preparação a partir do Excel quando necessário; a chamada separada a `read_data.py` é opcional se desejar apenas treinar e analisar. `analyze_results.py` lê métricas e previsões já gravadas, sem treinar novamente. A execução padrão completa `python run_models.py` deve ser reservada ao ambiente onde a viabilidade do TabPFN for confirmada.

### 17. Conferir os resultados e encerrar o ambiente

Os resultados são gravados em `results/`, tanto no container como na pasta local, por meio do bind mount. Principais arquivos:

| Arquivo | Finalidade |
|---|---|
| `eda_*.csv`, `eda_*.png`, `eda_resultados.zip` | Diagnóstico exploratório e pacote da EDA |
| `auditoria_base.csv`, `base_analitica_ids.csv`, `dicionario.csv` | Elegibilidade, identificação e esquema |
| `folds_ids.csv`, `resumo_folds.csv` | Alocação dos registros e grupos |
| `metricas_folds.csv`, `resumo_metricas.csv` | Resultados individuais, parâmetros, tempos e dispersão |
| `previsoes.csv`, `falhas.csv` | Previsões e falhas registradas |
| `diferencas_pareadas.csv`, `diferencas_por_estudo.csv`, `mae_global_por_estudo.csv` | Comparações descritivas |
| `mae_cenarios.png`, `mae_cenarios_log.png` | Gráficos de desempenho |
| `importancia_permutacao.csv`, `sensibilidade_profundidade.csv` | Interpretabilidade e sensibilidade do RF |
| `metadados.json`, `requirements.txt`, `README.md` | Configuração, proveniência, versões e documentação da execução, dentro de `results/` |
| `resultados_experimentos_profundidade.zip` | Pacote dos resultados experimentais |

O README e o requirements dentro de `results/` são gerados pelo pipeline e não substituem os arquivos da raiz do repositório.

**Linux — conferir os arquivos após a execução:**

```bash
ls -lh results/
cat results/metadados.json
cat results/falhas.csv
```

Para encerrar o servidor Jupyter, use `Ctrl+C` no terminal onde ele está em execução e confirme, se solicitado. Saia do shell com `exit`. Se não houver outras tarefas no container, pare-o pelo terminal Linux:

```bash
docker stop projeto-219044
```

Para voltar em outro momento, execute `docker start projeto-219044` e repita as seções 13–15 (sem reinstalar as dependências).

### 18. Controle de versão e rastreabilidade da reprodução

O Git é utilizado no Linux hospedeiro, fora do Docker. Para obter alterações futuras, preserve os resultados anteriores, verifique o estado local e, se não houver alterações conflitantes, execute:

```bash
git status
git pull --ff-only origin main
```

A planilha original fica em `data/` e está excluída pelo `.gitignore`. Antes de adicionar resultados, revise os arquivos derivados, suas condições de reutilização e atribuição, eventuais dados sensíveis e credenciais. Não versione pesos do modelo, tokens, caches ou arquivos de configuração privados. A versão de referência dos baselines pode ser identificada com commit e tag; só crie e envie uma tag após revisão e com autorização da equipe. Para preservar a reprodutibilidade, registre o commit usado, o hash da planilha, as versões efetivamente instaladas e se o TabPFN foi habilitado. Não confunda o sucesso dos testes computacionais com a validação científica do projeto.

### Referências essenciais

- Wu, P. et al. (2026). *A global dataset of soil microplastics (2005–2026).* Earth System Science Data Discussions. Preprint. [DOI: 10.5194/essd-2026-536](https://doi.org/10.5194/essd-2026-536).
- Wu, P. et al. (2026). *A global dataset of soil microplastics (2005–2026).* Zenodo, v1. [DOI: 10.5281/zenodo.20806151](https://doi.org/10.5281/zenodo.20806151).
- Hollmann, N. et al. (2025). *Accurate predictions on small data with a tabular foundation model.* Nature, 637, 319–326. [DOI: 10.1038/s41586-024-08328-6](https://doi.org/10.1038/s41586-024-08328-6).
- Goliatt, L. (2026). *Projeto Final: Pesquisa Orientada por Dados — Disciplina 219044*. Material da disciplina, 24 páginas, UFJF.
