# Projeto Final — Disciplina 219044 | Microplásticos no solo

**Programa:** Pós-Graduação em Modelagem Computacional — UFJF  
**Equipe:** Francisco Dias, Gustavo Pimentel e Tiago Ribeiro  
**Professor:** Dr. Leonardo Goliatt

## Parte I — Experimento

### 1. Lacuna de pesquisa

Wu et al. (2026) identificam uma limitação na análise da abundância de microplásticos no solo:

> Therefore, sampling depth was treated as an uncertainty factor rather than explicitly modelled in the main abundance analyses.

**Fonte:** [Wu et al. (2026), *A global dataset of soil microplastics (2005–2026)*](https://doi.org/10.5194/essd-2026-536), preprint, seção 5, p. 16, linhas 363–364.

A distribuição desigual das amostras por profundidade, uso do solo e método de quantificação dificultou a análise explícita da profundidade. Investigamos se amostras superficiais, mais disponíveis, permitem prever a abundância em camadas profundas de estudos não vistos.

**Pergunta de pesquisa:** Em que medida modelos tradicionais e fundacionais treinados com amostras superficiais conseguem prever a abundância de microplásticos em camadas mais profundas de estudos não vistos?

**Hipótese:** Modelos fundacionais podem apresentar menor erro que modelos tradicionais otimizados ao prever abundância em camadas profundas sem exemplos profundos no treino.

![Fluxo do cenário A](docs/fluxo_experimentos.png)

*Figura 1 — Cenário A: o teste profundo avalia a hipótese e o teste superficial complementar utiliza os mesmos modelos e publicações reservadas. Elaboração própria, diagrama esquemático sem dados simulados.*

### 2. Dados e preparação

A base [Zenodo v1 — Wu et al. (2026)](https://doi.org/10.5281/zenodo.20806151), licenciada sob CC BY 4.0, contém 6.197 registros, 4.901 locais, 49 países e 297 publicações. A aba `information` fornece os preditores; `characteristics` é auditada.

- **Alvo:** `abundance_corrected`, com valores finitos, não negativos, CF positivo e consistência com `abundance_numeric × CF`.
- **Preditores (9):** limites superior e inferior de profundidade, tamanhos mínimo e máximo, latitude, longitude, uso do solo, pré-tratamento e método analítico.
- **Recorte de 20 cm:** amostras inteiramente até o limiar são superficiais; as inteiramente a partir dele são profundas. Intervalos de transição, pontuais, ausentes ou inválidos não entram no experimento. Duplicatas exatas sem ID são tratadas e auditadas.
- **Filtros experimentais:** quantil de abundância e lista de publicações configuráveis. A exclusão de publicações após observar erros elevados é uma análise de sensibilidade pós-hoc, não definitiva nem evidência de registros inválidos. A base original é preservada.

Na configuração de referência, o filtro por quantil está desativado e nove publicações são excluídas experimentalmente. A base analítica contém 4.643 registros (4.265 superficiais e 378 profundos), após a exclusão de 294 registros por publicação. Essas contagens variam conforme a configuração.

### 3. Protocolo experimental

| Cenário | Treinamento | Teste |
|---|---|---|
| A — principal | Somente superficiais | Profundas; superficiais em avaliação complementar |
| B — opcional | Superficiais + profundas | Profundas |
| C — opcional | Superficiais + profundas, com o mesmo total de A | Profundas |

A validação usa três folds externos e dois internos agrupados por publicação (`GroupKFold`). As publicações reservadas para teste não participam do ajuste ou da busca interna. Os modelos compartilham as mesmas divisões. O teste superficial complementar reutiliza os modelos ajustados em A.

| Modelo | Estratégia |
|---|---|
| Mediana | Referência estatística, sem preditores |
| Random Forest, XGBoost, LightGBM e CatBoost | Busca de hiperparâmetros por MAE; ajuste integral ou ensemble por blocos |
| TabPFN v2 | Pesos pré-treinados, sem fine-tuning; ensemble por blocos em CPU |

O pré-processamento (imputação, padronização e codificação categórica) é ajustado apenas no treino. A transformação `log1p` do alvo é opcional; as previsões e métricas são calculadas na escala original corrigida. O TabPFN utiliza blocos independentes e agrega as previsões por média. A estratégia de blocos dos tradicionais é configurável separadamente e também se aplica à validação interna; não é treinamento incremental.

### 4. Avaliação, resultados e limitações

O **MAE profundo** é a métrica principal. RMSE, R², MAE por publicação, dispersão entre folds, tempo e memória antes/depois complementam a avaliação. Quando habilitado, o Random Forest é interpretado por importância de permutação e sensibilidade à profundidade, sem inferência causal.

O relatório dinâmico da seção 10 do notebook apresenta as métricas da execução, compara os modelos e avalia a hipótese. Os resultados e metadados efetivos ficam em `results/`.

As conclusões são exploratórias. Permanecem pendentes a confirmação das unidades por registro, a disponibilidade pré-medição dos tamanhos, a auditoria de campanhas compartilhadas e a validação espacial independente. A separação por publicação não garante independência geográfica. A seleção pós-hoc das publicações limita a generalização das conclusões.

A matriz de rastreabilidade dos marcos T01 a T28 está na seção 9 do notebook. As seções 5, 10 e 11 reúnem os materiais e as pendências de convite, checkpoints, manuscrito, revisão e entrega. Os princípios FAIR são documentados por DOI, licença da base, hashes, dicionário, IDs, arquivos CSV/JSON, parâmetros e versões. A licença do código e o depósito final permanecem pendentes.

---

## Parte II — Reprodução local com Docker e Jupyter

### 5. Preparar o projeto

Pré-requisitos: Linux, Git, Docker Engine, internet e espaço em disco. A execução é exclusivamente em CPU.

**Linux — fora do container:**

```bash
git clone https://github.com/itfrancisconeto/projeto-final-disciplina-219044.git
cd projeto-final-disciplina-219044
mkdir -p data results
```

Obtenha a planilha no [Zenodo](https://zenodo.org/records/20806151) ou utilize a cópia de referência da equipe. Salve-a em `data/`:

```bash
cp "$HOME/Downloads/A global dataset of soil microplastics (2005-2026).xlsx" data/
sha256sum "data/A global dataset of soil microplastics (2005-2026).xlsx"
git rev-parse HEAD
```

Para reprodução exata, confira o hash da cópia utilizada em `results/metadados.json`. A identidade binária da cópia local com o MD5 publicado não está demonstrada. A auditoria opcional de unidades utiliza `data/unidades_confirmadas.csv` (`ID,unidade,fonte`, com unidade `items/kg`).

### 6. Criar o container e instalar dependências

**Linux — na raiz do projeto, somente na primeira instalação:**

```bash
PASTA="$(pwd -P)"
docker run -dit \
  --name projeto-219044 \
  --mount "type=bind,source=$PASTA,target=/workspace/projeto-final-disciplina-219044" \
  -w /workspace/projeto-final-disciplina-219044 \
  -p 127.0.0.1:8889:8889 \
  python:3.12-slim bash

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

Se o container já existir, utilize `docker start projeto-219044`. Se a porta 8889 estiver ocupada, escolha outra porta no host na criação do container.

### 7. Configurar os experimentos

Os parâmetros estão centralizados em [`src/config.py`](src/config.py). Os valores abaixo correspondem à configuração de referência; consulte o arquivo para os valores vigentes.

| Parâmetro | Valor de referência / efeito |
|---|---|
| `MODELOS_ATIVOS`, `CENARIOS_ATIVOS` | Seis modelos/referências; cenário A. Selecionam o que será executado. |
| `USAR_LOG_ALVO` | `True`: usa `log1p` no ajuste; `False`: escala original. |
| `QUANTIL_OUTLIERS` | `1.0`: sem exclusão por quantil; `0.995`: percentil 99,5. |
| `PUBLICACOES_EXCLUIDAS` | `E139`, `E048`, `E243`, `E271`, `E200`, `E276`, `E209`, `E089`, `E126`; `[]` desativa esse filtro experimental. |
| `LIMIAR` | `20` cm; separação experimental. |
| `LIMITE`, `LIMITES`, `N_FOLDS` | Diagnósticos da EDA; alinhe `LIMITE` e `LIMIAR` quando necessário. |
| `K_EXTERNO`, `K_INTERNO` | `3`, `2`; folds de avaliação e busca interna. |
| `SEED`, `N_JOBS` | `42`, `2`; semente e paralelismo em CPU. |
| `NUM`, `CAT` | Seleção dos preditores numéricos e categóricos. |
| `USAR_BLOCOS_MODELOS_TRADICIONAIS` | `True`: ensemble por blocos; `False`: ajuste integral. |
| `TRADICIONAIS_MAX_REGISTROS` | `500`: máximo de registros por bloco tradicional. |
| `TABPFN_MAX_REGISTROS` | `500`: máximo de registros por bloco do TabPFN. |
| `TABPFN_ESTIMADORES`, `TABPFN_THREADS`, `TABPFN_LOTE` | `1`, `2`, `16`; estimadores por bloco, threads e lote de predição. |
| `TABPFN_AGREGACAO` | `mean`: média das previsões. |
| `configuracao_modelos(ctx)` | Hiperparâmetros, grades de busca e pré-processamento. |

Alterar parâmetros exige nova execução completa. Aumentar o tamanho dos blocos pode aumentar o consumo de memória; não garante menor erro.

### 8. Testar e iniciar o Jupyter

**Linux — entrar no container com o UID/GID local:**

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

Confirme `OK` nos testes. Mantenha o terminal aberto, acesse `http://localhost:8889` e informe o token. Para recuperar o token em outro terminal Linux:

```bash
docker exec -u "$(id -u):$(id -g)" \
  -e HOME=/tmp/projeto-home \
  projeto-219044 jupyter server list
```

Se o container existente não tiver porta publicada, consulte seu IP interno com `docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' projeto-219044` e acesse-o quando a rede bridge estiver acessível. Não compartilhe tokens.

### 9. Executar e preservar os resultados

Abra o notebook principal em `notebooks/` (versão v2), reinicie o kernel, execute todas as células em ordem e salve (`Ctrl+S`). A configuração é carregada por `criar_contexto(RAIZ)`.

O primeiro uso do TabPFN pode exigir o acesso aos [pesos pré-treinados](https://huggingface.co/Prior-Labs/TabPFN-v2-reg), sujeitos a condições próprias de licença e autenticação. Não versione credenciais.

**Linux — monitorar memória:**

```bash
docker stats projeto-219044
```

**Container — execução alternativa por scripts:**

```bash
python read_data.py
python run_models.py
python analyze_results.py
```

O último script analisa as saídas sem retreinar. Não é necessário executar os scripts quando se utiliza o notebook.

| Saídas em `results/` | Conteúdo |
|---|---|
| `eda_*`, `auditoria_base.csv`, `dicionario.csv` | EDA, qualidade e elegibilidade |
| `folds_ids.csv`, `resumo_folds.csv` | Divisões por publicação |
| `metricas_folds.csv`, `resumo_metricas.csv` | Métricas e custo computacional |
| `previsoes.csv`, `falhas.csv`, `mae_global_por_estudo.csv` | Previsões, falhas e erros por publicação |
| `importancia_permutacao.csv`, `sensibilidade_profundidade.csv` | Interpretabilidade |
| `metadados.json`, `requirements.txt`, arquivos ZIP | Configuração, versões e reprodução |

Preserve as saídas de cada execução antes de reexecutar, pois os arquivos são sobrescritos. A última célula do notebook reúne os pacotes de resultados e o notebook; confira se o nome do notebook nessa célula corresponde ao arquivo utilizado.

Ao terminar, encerre o Jupyter com `Ctrl+C`, saia do shell (`exit`) e, se não houver outras tarefas, execute `docker stop projeto-219044` no Linux. Use o Git fora do container e preserve o commit e o hash da planilha. Não versione o Excel bruto, pesos, tokens, caches ou o ZIP consolidado.

## Referências

- Wu, P. et al. (2026). *A global dataset of soil microplastics (2005–2026).* Earth System Science Data Discussions, preprint. [DOI](https://doi.org/10.5194/essd-2026-536).
- Wu, P. et al. (2026). *A global dataset of soil microplastics (2005–2026).* Zenodo, v1. [DOI](https://doi.org/10.5281/zenodo.20806151).
- Hollmann, N. et al. (2025). *Accurate predictions on small data with a tabular foundation model.* Nature, 637, 319–326. [DOI](https://doi.org/10.1038/s41586-024-08328-6).