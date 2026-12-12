# Projeto Final — Disciplina 219044 | Microplásticos no solo

**Programa:** Pós-Graduação em Modelagem Computacional — UFJF  
**Equipe:** Francisco Dias, Gustavo Pimentel e Tiago Ribeiro  
**Professor:** Dr. Leonardo Goliatt  
**Tema:** generalização vertical da predição da abundância de microplásticos no solo  
**Execução de referência (08/12/2026):** 63 avaliações externas concluídas em CPU, incluindo TabPFN v2, sem falhas registradas, com orçamento reduzido. A nova estratégia de treino integral por cenário e ensemble TabPFN em blocos ainda requer validação em execução completa. Resultados científicos exploratórios.

## Parte I — Descrição científica e metodológica

### 1. Contexto, lacuna e objetivo

O projeto compara modelos tradicionais e fundacionais de aprendizado de máquina na predição da abundância de microplásticos em camadas profundas do solo, utilizando dados de publicações não vistas durante o treinamento. A contribuição é experimental, não o desenvolvimento de um novo algoritmo.

A motivação vem de Wu et al. (2026), *A global dataset of soil microplastics (2005–2026)* ([preprint](https://doi.org/10.5194/essd-2026-536), [seção 5 — Limitations, p. 16, linhas 360–364](https://essd.copernicus.org/preprints/essd-2026-536/essd-2026-536.pdf#page=16)). Os autores apontam a disponibilidade desigual de amostras por profundidade e registram:

> Therefore, sampling depth was treated as an uncertainty factor rather than explicitly modelled in the main abundance analyses.

A profundidade foi tratada como fator de incerteza, em vez de ser explicitamente modelada nas principais análises de abundância. Essa limitação motiva o experimento, mas não comprova seu ineditismo nem constitui recomendação direta do TabPFN.

**Pergunta de pesquisa:** Em que medida modelos tradicionais e fundacionais treinados com amostras superficiais conseguem prever a abundância de microplásticos em camadas mais profundas de estudos não vistos?

**Research question:** How well can traditional and foundation models trained on shallow soil samples predict microplastic abundance in deeper layers from unseen studies?

**Hipótese:** Modelos fundacionais podem apresentar menor erro que modelos tradicionais otimizados ao prever abundância em camadas profundas sem exemplos profundos no treinamento.

**Hypothesis:** Foundation models may produce lower prediction errors than optimized traditional models when predicting microplastic abundance in deeper soil layers without deep-soil samples in the training data.

**Objetivo:** comparar a generalização vertical dos modelos e investigar a contribuição de amostras profundas no treinamento, controlando também a quantidade de registros.

### 2. Dados e critérios de seleção

| Característica | Descrição |
|---|---|
| Dataset | *A global dataset of soil microplastics (2005–2026)*, Wu et al. (2026) |
| Fonte | [Zenodo, v1](https://doi.org/10.5281/zenodo.20806151), 23/06/2026 |
| Licença | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Cobertura original | 6.197 registros, 4.901 locais, 49 países e 297 publicações |
| Formato | Excel; abas `information` (32 colunas) e `characteristics` (28), vinculadas por `ID` |
| Arquivo esperado | `data/A global dataset of soil microplastics (2005-2026).xlsx` |

A aba `information` fornece os dados dos experimentos; `characteristics` é auditada, mas não fornece preditores. O pipeline registra MD5 e SHA-256. A cópia utilizada não coincide com o MD5 publicado; sua identidade binária com a fonte pública não está demonstrada. Para reprodução exata, utilize a mesma cópia da equipe e confira [`results/metadados.json`](results/metadados.json).

#### Variável-alvo e preditores

O alvo operacional é `abundance_corrected`, com valores finitos e não negativos, `CF` positivo e consistência numérica com `abundance_numeric × CF` (Wu et al., seção 3.3).

| Preditor | Tipo |
|---|---|
| `Land use` — uso do solo | Categórico |
| `Sample pretreatment` — pré-tratamento | Categórico |
| `Identification and Quantification of MPs` — método analítico | Categórico |
| `Upper depth (cm)` — limite superior | Numérico |
| `Lower depth (cm)` — limite inferior | Numérico |
| `Size min(μm)` — tamanho mínimo | Numérico |
| `Size max(μm)` — tamanho máximo | Numérico |

Coordenadas servem apenas ao diagnóstico espacial. Propriedades físico-químicas foram excluídas por baixa completude. ID, bibliografia, abundância original, CF e atributos de composição pós-medição não são preditores. Os limites de tamanho devem representar informações disponíveis no momento da predição; essa condição ainda requer confirmação.

**Unidades:** a fonte preserva medições em massa sem convertê-las em contagens, e a planilha não informa a unidade por registro. CF válido não comprova homogeneidade de unidades. As métricas são expressas na escala numérica da abundância corrigida, sem pressupor itens/kg para todos os registros. O arquivo opcional `data/unidades_confirmadas.csv` (`ID,unidade,fonte`, IDs únicos, fonte não vazia e unidade `items/kg`) permite restringir o estudo a registros efetivamente auditados. A execução de referência não utiliza essa restrição.

#### Profundidade e base analítica

Após avaliar limiares de 10, 15, 20, 30, 40 e 50 cm na EDA, adotou-se 20 cm como recorte operacional, sem otimização pelo desempenho preditivo:

- **Superficial:** intervalo completo até 20 cm (limite inferior ≤ 20 cm).
- **Profunda:** intervalo completo a partir de 20 cm (limite superior ≥ 20 cm).
- Intervalos de transição, pontuais, ausentes ou inválidos são excluídos; profundidades não são imputadas.

Duas repetições exatas, desconsiderando ID, foram colapsadas e registradas para auditoria (podem representar réplicas). Não houve exclusão por magnitude da abundância.

| Camada | Registros | Publicações |
|---|---:|---:|
| Superficial | 4.409 | 238 |
| Profunda | 528 | 36 |
| **Total** | **4.937** | **240 distintas** |

Uma publicação pode conter ambas as camadas. O agrupamento bibliográfico não garante independência de campanhas entre publicações diferentes.

### 3. Desenho experimental

Por padrão, `CENARIOS_ATIVOS` em `src/config.py` habilita somente A: treino superficial e teste profundo de publicações não vistas. B e C são opcionais e permanecem disponíveis para comparações complementares.

Todos os modelos recebem o mesmo conjunto elegível de treino por cenário e fold. A e B utilizam todos os registros elegíveis das respectivas camadas. C seleciona superficiais de A sem reposição, com semente fixa e prioridade à cobertura das publicações, sem consultar o alvo. O TabPFN processa esse conjunto em blocos equilibrados e disjuntos de até 500 registros, em sequência, e agrega as previsões na escala original por média aritmética. Não se trata de treinamento incremental nem equivale a um único contexto integral.

| Cenário | Superficiais | Profundas | Total de treino | Finalidade |
|---|---:|---:|---:|---|
| A | S | 0 | S | Generalização vertical — comparação principal |
| B | S | D | S + D | Adição de exemplos profundos a A |
| C | S − D | D | S | Substituição de superficiais de A, usando os mesmos profundos de B |

S e D são os números de superficiais e profundas elegíveis no fold, excluídas as publicações de teste. C exige 0 < D < S.

São utilizados três folds externos por publicação (`GroupKFold`), cada um com 176 registros profundos de teste (9, 13 e 14 publicações, respectivamente). Os mesmos IDs de teste são mantidos em todos os cenários e modelos. Nenhuma publicação de teste participa do treino ou da busca de hiperparâmetros. Os dois folds internos também são agrupados por publicação. Semente: 42.

Os cinco folds exploratórios da EDA não são usados na avaliação final. As alocações efetivas de cada execução são gravadas em [`folds_ids.csv`](results/folds_ids.csv) e [`resumo_folds.csv`](results/resumo_folds.csv).

#### Pré-processamento e modelos

O `Pipeline` do scikit-learn utiliza imputação mediana, padronização numérica, categoria explícita de ausência e one-hot (frequência mínima 5, categorias desconhecidas ignoradas), ajustados apenas no treino. Os seis modelos de aprendizado de máquina usam `log1p` no alvo e `expm1` na inversão, com limite inferior zero. A mediana e as métricas são calculadas na escala original corrigida.

| Modelo | Configuração / busca |
|---|---|
| Mediana (`DummyRegressor`) | Referência estatística |
| Random Forest (RF) | 100 árvores; `min_samples_leaf`: 2, 8 |
| XGBoost | 100 estimadores; learning rate 0,08; `max_depth`: 3, 6 |
| LightGBM | 100 estimadores; learning rate 0,08; `num_leaves`: 15, 31 |
| CatBoost | 100 iterações; learning rate 0,08; `depth`: 4, 6 |
| MLP | Até 250 iterações; `hidden_layer_sizes`: (32,), (64, 32) |
| TabPFN v2 | 2.0.9; CPU; 1 estimador por bloco; ensemble por média; sem fine-tuning ou busca |

Os cinco modelos tradicionais utilizam `GridSearchCV` (duas configurações × dois folds internos + refit), com MAE como critério de seleção. O TabPFN utiliza pesos pré-treinados e aprendizado em contexto. Referência: [Hollmann et al. (2025)](https://doi.org/10.1038/s41586-024-08328-6).

#### Configuração computacional

A execução integral anterior do TabPFN, com mais de 4.000 registros e quatro estimadores, foi interrompida pelo Linux por falta de memória (OOM). A execução de referência com até 500 registros por cenário concluiu todas as avaliações em Linux/Docker, Python 3.12.16, oito CPUs lógicas, 19,35 GiB de RAM e 15 GiB de swap, sem GPU. A nova estratégia mantém os parâmetros de CPU e limita apenas o contexto individual do TabPFN, centralizado em [`src/config.py`](src/config.py):

| Parâmetro | Valor |
|---|---|
| `TABPFN_MAX_REGISTROS` | 500 por bloco |
| `TABPFN_AGREGACAO` | `mean` |
| `TABPFN_ESTIMADORES` | 1 |
| `TABPFN_THREADS` | 2 |
| `TABPFN_LOTE` | 16 |
| `device` | `cpu` |
| `ignore_pretraining_limits` | `False` |
| `fit_mode` | `low_memory` |
| `memory_saving_mode` | `True` |
| `n_jobs` (TabPFN) | 1 |

A configuração anterior foi viável no hardware da equipe; a nova estratégia ainda precisa de validação real de tempo e memória. Cada bloco tem seu próprio pipeline, utiliza todos os registros de teste em lotes e é liberado após a predição. O número de blocos, tamanhos e semente são registrados em metricas_folds.csv.

#### Avaliação e interpretação

A métrica principal é MAE; também são calculados RMSE, R², MAE por publicação e dispersão entre folds. As diferenças são pareadas e descritivas, sem teste inferencial de superioridade ou equivalência. O RF, escolhido previamente, é interpretado em A (e B, se habilitado) por permutação agrupada (três repetições) e sensibilidade aos intervalos 20–30 e 30–40 cm observados em amostras profundas de publicações fora do teste. Apenas os limites são consultados; o treino A permanece superficial. Não há inferência causal.

São registrados parâmetros, número de ajustes, tempos de ajuste (incluindo busca e refit) e predição, RSS antes/depois (não o pico), previsões, hardware, versões e falhas.

### 4. Resultados históricos e resposta à pergunta de pesquisa (orçamento reduzido)

Com A = 375, B = 500 e C = 375 registros, a execução de 08/12/2026 concluiu **63 avaliações externas** (7 modelos/referências × 3 cenários × 3 folds), incluindo 9 do TabPFN, com **11.088 previsões** sobre 528 registros profundos distintos e nenhuma falha registrada.

MAE médio dos três folds (menor é melhor):

| Modelo | A | B | C |
|---|---:|---:|---:|
| Mediana | **14.754,28** | 14.719,91 | 14.682,08 |
| RF | 14.825,12 | 14.421,92 | 14.290,48 |
| XGBoost | 19.278,87 | 15.907,31 | 15.146,11 |
| LightGBM | 15.178,74 | **14.299,13** | **13.982,85** |
| CatBoost | 15.160,30 | 14.815,40 | 14.783,23 |
| MLP | 1,89 × 10²⁴ | 1.715.135,11 | 23.931,62 |
| TabPFN v2 | 16.109,12 | 14.773,79 | 14.560,43 |

Os gráficos em `results/` correspondem à execução mais recente, não necessariamente à execução histórica acima.

- **Cenário A:** a mediana teve o menor MAE; entre os modelos de aprendizado de máquina, o RF apresentou o menor erro. O MAE do TabPFN foi 8,66% maior que o do RF.
- **Cenários B e C:** todos os modelos reduziram o MAE médio em relação a A. O LightGBM teve o menor MAE em ambos. O TabPFN reduziu seu erro em 8,29% (B) e 9,61% (C).
- **Quantidade versus composição:** C apresentou MAE médio menor que B para todos os modelos, apesar de usar menos registros. A comparação A × C sugere benefício associado à inclusão de exemplos profundos com volume constante; uma única seleção amostral não permite generalizar esse resultado.
- **Capacidade preditiva:** os 63 valores individuais de R² foram negativos. A MLP apresentou previsões extremas, compatíveis com dificuldades de extrapolação amplificadas por `expm1`; elas foram mantidas.
- **Interpretabilidade:** as medianas previstas pelo RF em A foram iguais nos dois intervalos profundos em todos os folds; em B, variaram sem direção uniforme. Isso caracteriza o comportamento do modelo, não um efeito ambiental comprovado.
- **Custo:** o TabPFN consumiu aproximadamente 9,24 minutos no total das nove avaliações (ajuste + predição), com predição média de 43,21 s, 101,88 s e 38,48 s em A, B e C. RSS antes/depois não mede pico de RAM.

**Resposta à pergunta:** os modelos apresentaram generalização vertical limitada em publicações não vistas. Incluir amostras profundas melhorou os erros médios, mas não resolveu a baixa capacidade preditiva.

**Hipótese:** não sustentada nesta configuração. O TabPFN não superou os melhores modelos tradicionais no cenário principal A. Trata-se de uma conclusão descritiva, não de rejeição estatística nem de inferioridade universal do modelo fundacional.

A execução anterior, com contexto integral dos modelos tradicionais e sem resultados do TabPFN, permanece uma comparação complementar no histórico do projeto. As conclusões desta execução histórica restringem-se ao orçamento reduzido e não demonstram equivalência com o contexto integral ou com o ensemble por blocos.

### 5. Organização, FAIR e pendências

```text
projeto-final-disciplina-219044/
├── README.md
├── requirements.txt
├── .gitignore
├── read_data.py          # EDA, preparação e folds
├── run_models.py         # Treinamento, interpretação e exportação
├── analyze_results.py    # Análise dos resultados salvos
├── data/                # Excel e auditoria opcional das unidades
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

Notebook e scripts compartilham as funções de `src/`. A rastreabilidade detalhada das atividades e páginas dos slides do professor permanece nas células Markdown e na matriz da seção 19 do notebook.

| Seções do notebook | Atividade | Slides |
|---|---|---|
| 0–11 | Configuração, proveniência e EDA | 6, 9–13, 17–20 |
| 12–13 | Consolidação, cenários e validação agrupada | 6, 9–13, 20–21 |
| 14–15 | Pré-processamento, modelos e avaliação | 11–14, 17, 20 |
| 16–17 | Comparações e interpretabilidade | 14–15, 19, 24 |
| 18–20 | FAIR, rastreabilidade e síntese científica | 5, 13–19, 24 |

| FAIR | Evidência |
|---|---|
| F — Localizável | DOI, versão, fonte e hashes em metadados |
| A — Acessível | Fonte pública e instruções de acesso e reprodução |
| I — Interoperável | CSV, JSON, dicionário, IDs e unidades documentadas |
| R — Reutilizável | Licença da base, código modular, testes, parâmetros, sementes e alocações |

A licença CC BY 4.0 dos dados não se estende ao código ou aos pesos do TabPFN. Preserve a atribuição aos autores e fontes primárias; a licença do código e o depósito definitivo com DOI estão pendentes.

**Pendências científicas:** auditoria das unidades por ID e disponibilidade prospectiva dos preditores de tamanho; independência de campanhas; estabilidade com outras sementes; validação da lacuna e discussão dos resultados com professor e especialista; manuscrito em inglês com CRediT. Não há teste prospectivo independente nem confirmação de causalidade ou contaminação real a partir das previsões.

**Especialista candidato:** Yang Su (École Normale Supérieure–PSL, França), coautor e correspondente do preprint, `yang.su@ens.fr`. Convite/participação não confirmados. Os checkpoints da disciplina compreendem proposta (1–2 páginas), resultados preliminares e revisão do manuscrito.

---

## Parte II — Reprodução local com Docker e Jupyter

### 6. Pré-requisitos e dados

Linux, [Git](https://git-scm.com/download/linux), [Docker Engine](https://docs.docker.com/engine/install/), acesso à internet, espaço em disco e permissão no GitHub. Os comandos **Linux** são executados fora do Docker; os comandos **Container**, dentro dele. As dependências Python ficam somente no container; código e resultados são compartilhados por bind mount.

**Linux:**

```bash
git clone https://github.com/itfrancisconeto/projeto-final-disciplina-219044.git
cd projeto-final-disciplina-219044
mkdir -p data results
```

Baixe o Excel do [Zenodo v1](https://zenodo.org/records/20806151) ou obtenha a cópia de referência da equipe. Exemplo para arquivo já baixado:

```bash
cp "$HOME/Downloads/A global dataset of soil microplastics (2005-2026).xlsx" data/
sha256sum "data/A global dataset of soil microplastics (2005-2026).xlsx"
git rev-parse HEAD
```

Não substitua inadvertidamente a cópia de referência. Confira o hash em `results/metadados.json`. Para repositório privado, solicite acesso e use autenticação autorizada, sem gravar credenciais em comandos ou arquivos versionados.

### 7. Criar o container e instalar dependências

**Linux — na raiz do projeto, somente na primeira instalação:**

```bash
PASTA="$(pwd -P)"
docker run -dit \
  --name projeto-219044 \
  --mount "type=bind,source=$PASTA,target=/workspace/projeto-final-disciplina-219044" \
  -w /workspace/projeto-final-disciplina-219044 \
  -p 127.0.0.1:8889:8889 \
  python:3.12-slim bash
```

Se o container já existir, não o recrie: use `docker start projeto-219044`. A porta publicada é recomendada para novas instalações; se 8889 estiver ocupada, utilize outra porta do host (por exemplo, `127.0.0.1:8890:8889`).

**Linux — entrar como root para instalar:**

```bash
docker exec -it -u root projeto-219044 bash
```

**Container:**

```bash
cd /workspace/projeto-final-disciplina-219044
apt-get update
apt-get install -y --no-install-recommends libgomp1
python -m pip install -r requirements.txt
python -m pip install notebook
python -m pip check
exit
```

`libgomp1` evita a falha de importação do LightGBM. As principais versões estão fixadas em `requirements.txt`; as versões efetivas constam em `results/requirements.txt` e `results/metadados.json`. Imagem e dependências não integralmente fixadas podem variar. Reinstale apenas se recriar o container.

### 8. Testar e iniciar o Jupyter

**Linux — entrar com o UID/GID local para preservar permissões:**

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
jupyter notebook --ip=0.0.0.0 --port=8889 --no-browser
```

Os seis testes devem retornar `OK`. Eles verificam configuração, folds, análise, cobertura e agregação dos blocos e tratamento de falhas com dados artificiais e mocks, sem executar o TabPFN real. A mensagem `I have no name!` para UID numérico não impede a execução.

Mantenha o terminal aberto. Acesse `http://localhost:8889` no navegador e informe o token gerado. No container original da equipe, sem publicação de porta, obtenha o IP interno (Linux com rede bridge acessível):

```bash
docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' projeto-219044
```

Acesse `http://IP_DO_CONTAINER:8889`. Exemplo: `http://172.17.0.2:8889`. Para recuperar o token, em outro terminal Linux:

```bash
docker exec -u "$(id -u):$(id -g)" \
  -e HOME=/tmp/projeto-home \
  projeto-219044 jupyter server list
```

Não compartilhe tokens nem desative a autenticação.

### 9. Executar os experimentos

Abra [`notebooks/Microplasticos_Solo_Experimentos_Profundidade_CPU.ipynb`](notebooks/Microplasticos_Solo_Experimentos_Profundidade_CPU.ipynb) com kernel Python 3 (ipykernel). Na seção 0, a configuração completa é:

```python
ctx = criar_contexto(RAIZ, executar_tabpfn=True)
```

O primeiro uso pode baixar os pesos do [TabPFN v2 regressor](https://huggingface.co/Prior-Labs/TabPFN-v2-reg), sujeitos a condições próprias de acesso e licença. Autentique-se, se necessário, no ambiente do usuário do Jupyter (por exemplo, `hf auth login`, se disponível), sem versionar credenciais.

Antes de executar novamente, preserve os resultados anteriores fora do projeto, pois o pipeline sobrescreve as saídas. Reinicie o kernel, execute todas as células em ordem (seções 0–20) e salve o notebook (`Ctrl+S`). Não é necessário executar os scripts separadamente.

**Linux — monitore a memória durante a execução:**

```bash
docker stats projeto-219044
```

Em outro terminal, `watch -n 1 free -h` acompanha RAM e swap. Se ocorrer encerramento do kernel, investigue o OOM com `sudo dmesg -T | grep -iE 'out of memory|oom|killed process' | tail -20`. O aviso de lentidão do TabPFN em CPU não é uma falha. O encerramento pelo sistema operacional pode não aparecer em `falhas.csv`.

A configuração atual utiliza até 500 registros por bloco do TabPFN e todos os registros elegíveis de cada cenário para os demais modelos. Em hardware insuficiente, `executar_tabpfn=False` permite executar apenas os modelos tradicionais e a mediana com o novo desenho (18 avaliações e 3.168 previsões esperadas com somente A e os seis modelos/referências habilitados na base de referência). Nesse caso, a comparação fundacional permanece incompleta. Valide o tempo e a memória antes da execução completa; se alterar as amostras, repita todos os modelos de forma comparável.

**Execução alternativa por scripts (Container, na raiz):**

```bash
python read_data.py
python run_models.py
python analyze_results.py
```

`run_models.py` reconstrói a preparação se necessário e habilita TabPFN por padrão; `read_data.py` é opcional para treinamento. Para desabilitar o fundacional, substitua `python run_models.py` por:

```bash
python -c "from src.config import criar_contexto; from run_models import executar; executar(criar_contexto(executar_tabpfn=False))"
```

`analyze_results.py` lê as saídas gravadas, sem retreinar; a síntese visual da seção 20 é apresentada no notebook.

### 10. Conferir e preservar os resultados

Os arquivos em `results/` ficam disponíveis diretamente no Linux por meio do volume compartilhado.

| Arquivos | Conteúdo |
|---|---|
| `eda_*`, `eda_resultados.zip` | Diagnóstico exploratório |
| `auditoria_base.csv`, `base_analitica_ids.csv`, `dicionario.csv` | Elegibilidade e esquema |
| `folds_ids.csv`, `resumo_folds.csv` | Alocações |
| `metricas_folds.csv`, `resumo_metricas.csv` | Métricas, dispersão e custos |
| `previsoes.csv`, `falhas.csv` | Predições e falhas |
| `diferencas_pareadas.csv`, `diferencas_por_estudo.csv`, `mae_por_estudo.csv`, `mae_global_por_estudo.csv` | Comparações por fold e publicação |
| `mae_cenarios*.png` | Gráficos de desempenho |
| `importancia_permutacao.csv`, `sensibilidade_profundidade.csv` | Interpretação do RF |
| `metadados.json`, `requirements.txt`, `README.md` | Proveniência e configuração da execução |
| `resultados_experimentos_profundidade.zip` | Pacote experimental |

**Linux:**

```bash
ls -lh results/
cat results/metadados.json
cat results/falhas.csv
```

Com somente A, todos os sete modelos habilitados e a mesma base de referência, espere 21 avaliações, 3.696 previsões, `tabpfn_solicitado: true` nos metadados e `falhas.csv` apenas com cabeçalho. As contagens podem variar com outra planilha ou auditoria de unidades. O README e as dependências gerados em `results/` não substituem os arquivos da raiz.

Para encerrar, use `Ctrl+C` no terminal do Jupyter, confirme se solicitado e saia do shell (`exit`). Se não houver outras tarefas, execute `docker stop projeto-219044` no Linux. Para retomar, `docker start projeto-219044` e repita o acesso da seção 8.

O Git deve ser utilizado fora do Docker. Antes de atualizar o repositório, preserve os resultados e confira `git status`; sem alterações conflitantes, use `git pull --ff-only origin main`. Registre o commit, o hash da planilha e as versões utilizadas. Não versione Excel bruto, pesos, tokens, caches ou o ZIP consolidado de compartilhamento (`resultados_completos_projeto_219044.zip`). Revise a atribuição e as condições de reuso dos dados derivados.

## Referências essenciais

- Wu, P. et al. (2026). *A global dataset of soil microplastics (2005–2026).* Earth System Science Data Discussions. Preprint. [DOI: 10.5194/essd-2026-536](https://doi.org/10.5194/essd-2026-536).
- Wu, P. et al. (2026). *A global dataset of soil microplastics (2005–2026).* Zenodo, v1. [DOI: 10.5281/zenodo.20806151](https://doi.org/10.5281/zenodo.20806151).
- Hollmann, N. et al. (2025). *Accurate predictions on small data with a tabular foundation model*. Nature, 637, 319–326. [DOI: 10.1038/s41586-024-08328-6](https://doi.org/10.1038/s41586-024-08328-6).
- Goliatt, L. (2026). *Projeto Final: Pesquisa Orientada por Dados — Disciplina 219044*. Material da disciplina, 24 páginas, UFJF.
