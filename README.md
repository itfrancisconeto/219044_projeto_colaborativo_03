# Projeto Final — Disciplina 219044

**Equipe:** Francisco Dias, Gustavo Pimentel e Tiago Ribeiro  
**Professor:** Dr. Leonardo Goliatt  
**Tema:** generalização da predição da abundância de microplásticos no solo por profundidade.

## 1. Pergunta de pesquisa e hipótese (slides 5, 9–10, 21)

*How well can traditional and foundation models trained on shallow soil samples predict microplastic abundance in deeper layers from unseen studies?*

Hipótese: modelos fundacionais podem apresentar menor erro que modelos tradicionais otimizados ao prever a abundância em camadas profundas sem exemplos profundos no treinamento. A lacuna parte de Wu et al. (2026), preprint, §5, p. 16, linhas 360–364: a disponibilidade desigual de registros por profundidade e a insuficiência de algumas categorias limitaram a estratificação das análises principais. A proposta avalia generalização preditiva, não causalidade ou transporte vertical. A validação científica da lacuna, do recorte e da hipótese pelo professor e especialista permanece necessária.

## 2. Estrutura

```text
projeto-final-disciplina-219044/
├── README.md
├── requirements.txt
├── read_data.py
├── run_models.py
├── analyze_results.py
├── data/          # Excel de origem e auditoria opcional de unidades
├── notebooks/     # notebook didático, §§0–19
├── src/           # código compartilhado das etapas
│   ├── __init__.py
│   ├── config.py
│   ├── dados.py
│   ├── modelos.py
│   └── analise.py
├── results/       # CSV, JSON, PNG, README e ZIP gerados
└── tests/         # verificações automatizadas
    └── test_pipeline.py
```

Não há diretórios `raw`, `processed`, `figures` ou `tables`. Cada pasta obrigatória conserva `.gitkeep`; `.gitignore` impede o envio acidental do Excel bruto e de arquivos locais de ambiente. Os módulos em `src/` são a única implementação computacional. O notebook conserva o texto metodológico original e chama cada etapa do mesmo código usado pelos scripts.

## 3. Dados e FAIR (slides 6, 17–18)

- Wu et al. (2026), *A global dataset of soil microplastics (2005–2026)*, versão 1: https://doi.org/10.5281/zenodo.20806151 (CC BY 4.0).
- Preprint associado: https://doi.org/10.5194/essd-2026-536 (em revisão no contexto da proposta).
- Arquivo esperado: `data/A global dataset of soil microplastics (2005-2026).xlsx`. Obtenha do Zenodo ou utilize a cópia já autorizada pela equipe. O Excel não é incluído neste pacote. Os hashes da cópia efetivamente usada são registrados; a divergência autorizada não bloqueia a execução.
- A aba `information` fornece as variáveis; `characteristics` é auditada por ID, não utilizada como preditor. Dicionário, tipos, IDs e esquema das duas abas são exportados.
- **Alvo:** `abundance_corrected`, operacionalmente selecionado por consistência com `abundance_numeric × CF`. A planilha não identifica a unidade por linha. Não afirmar que todos os valores são itens/kg até auditoria. Opcionalmente, colocar `data/unidades_confirmadas.csv` com colunas `ID,unidade,fonte` (unidade exatamente `items/kg`, fonte não vazia, IDs únicos) para restringir a análise a registros confirmados.
- **Preditores:** `Land use`, `Sample pretreatment`, `Identification and Quantification of MPs`, `Upper depth (cm)`, `Lower depth (cm)`, `Size min(μm)` e `Size max(μm)`. Coordenadas apenas para diagnóstico. Faixas de tamanho devem ser conhecidas antes da predição; confirmar com especialista. A correção do alvo depende do tamanho, o que limita a interpretação causal.
- **Recorte:** 20 cm, operacional e não universal. Superficial: intervalo inteiro até 20 cm; profunda: intervalo inteiro a partir de 20 cm. Excluir intervalos de transição, inválidos, pontuais ou ausentes; não remover outliers por magnitude. Repetições exatas exceto ID são colapsadas conforme o notebook original, com auditoria.

## 4. Execução local ou Docker — CPU

A partir da raiz do repositório, com Python e pip no ambiente do projeto:

```bash
python -m pip install -r requirements.txt
python read_data.py
python run_models.py
python analyze_results.py
```

`read_data.py` executa EDA, consolidação e construção de folds (0–13). `run_models.py` reconstrói a preparação diretamente do Excel para preservar tipos, grupos e critérios sem depender de arquivos intermediários; depois treina, interpreta RF e registra metadados. `analyze_results.py` lê os CSVs produzidos e gera as comparações e gráficos, sem treinar de novo. O tempo de treinamento inclui a busca interna e o refit. Os arquivos são atualizados a cada execução; para comparar execuções distintas, preserve externamente o pacote ZIP anterior antes de repetir o treinamento. Não misture arquivos de execuções diferentes.

Alternativamente, abra `notebooks/Microplasticos_Solo_Experimentos_Profundidade_CPU.ipynb` e execute as células em ordem. No Colab, disponibilize a estrutura completa (não apenas o notebook), selecione CPU sem acelerador e execute a célula de instalação. Se solicitado, reinicie o kernel após instalar dependências. O Excel pode ser enviado pela célula de importação, que o armazenará em `data/` com o nome esperado. A instalação local não é automática.

TabPFN v2 (`tabpfn==2.0.9`) utiliza CPU, quatro estimadores, contexto integral, `ignore_pretraining_limits=True`, sem fine-tuning; pesos/licença/acesso devem ser verificados em https://huggingface.co/Prior-Labs/TabPFN-v2-reg. Autentique-se no ambiente se necessário, nunca grave credenciais no repositório. O processamento e a RAM podem ser elevados. Os demais modelos são executados em CPU. A falha de um modelo é registrada em `results/falhas.csv` e não substituída por resultado fictício. A comparação completa depende dos nove ajustes fundacionais concluídos. A instalação e execução real do TabPFN ainda não foram validadas no ambiente desta migração.

`requirements.txt` preserva as versões de modelos fixadas no notebook original. As versões efetivamente usadas são exportadas para `results/requirements.txt` e `results/eda_requirements.txt`; o arquivo da raiz não é sobrescrito. O conjunto completo de dependências não foi reinstalado nesta migração.

## 5. Protocolo experimental (slides 10–15, 20–21)

- 3 folds externos agrupados por publicação; 2 folds internos por publicação; semente 42. Testes profundos idênticos nos três cenários e disjuntos dos grupos de treinamento.
- A: somente superficiais; B: superficiais e profundos; C: mesmo número de registros de A, substituindo parte dos superficiais pelos profundos de B. Sorteio fixo sem usar o alvo.
- Mediana de treino como referência; RF, XGBoost, LightGBM, CatBoost e MLP com GridSearchCV, duas configurações por modelo; TabPFN v2 sem busca de hiperparâmetros. Transformação `log1p` e inversão `expm1` em todos os regressores com pipeline; mediana diretamente na escala original. Imputação, escala e one-hot ajustados apenas nos dados de treino.
- MAE principal, RMSE, R² e MAE por publicação na escala original corrigida. Dispersão entre folds e diferenças pareadas descritivas; não inferir equivalência ou causalidade. Interpretabilidade por permutação agrupada e sensibilidade de profundidade para RF pré-especificado (A/B).

## 6. Rastreabilidade das atividades do professor

| Atividade | Slides | Notebook | Implementação / evidência em `results/` |
|---|---|---|---|
| Equipe, problema, lacuna, pergunta, hipótese | 3–5, 9 | Introdução e §1 | README e notebook; aprovação pendente |
| Proveniência, licença e estrutura tabular | 6, 17–18 | §§1–2 | `dados.importar`, `dados.auditar_estrutura`; `eda_metadados.json` |
| Tipos, ausências, duplicações, dicionário, alvo | 6, 11, 17–18, 20 | §§3–4, 12 | `dados.diagnosticar`, `dados.documentar_variaveis`, `dados.consolidar`; `eda_qualidade.csv`, `dicionario.csv`, `auditoria_base.csv` |
| Grupos, vieses, distribuição, extremos e profundidade | 6, 10–11, 15, 20–21 | §§5–8 | `dados.agrupar_estudos`, `dados.analisar_alvo`, `dados.analisar_profundidade`, `dados.analisar_camadas`; `eda_*.csv` e `eda_*.png` |
| Validação, mesmos testes, prevenção de vazamento | 10–13, 20–21 | §§9, 12–14 | `dados.validacao_preliminar`, `dados.definir_folds`, `modelos.preparar_modelos`; `folds_ids.csv` |
| Baselines e modelo fundacional, orçamento | 11–13 | §§14–15 | `modelos.preparar_modelos`, `modelos.treinar`; `metricas_folds.csv`, `falhas.csv` |
| Métricas, dispersão, comparações | 14 | §§15–16.1 | `analise.resumir`, `analise.comparar_publicacoes`; `resumo_metricas.csv`, `diferencas_por_estudo.csv`, gráficos |
| Interpretabilidade e sensibilidade | 15 | §17 | `modelos.interpretar`; `importancia_permutacao.csv`, `sensibilidade_profundidade.csv` |
| Reprodutibilidade, FAIR e rastreabilidade | 17–19 | §§0, 1–4, 10, 18–19 | `config.py`, `dados.exportar_eda`, `analise.exportar`, `tests/`; `metadados.json`, `requirements.txt`, README e ZIPs |
| Especialista, checkpoints, proposta e artigo | 7–10, 16, 19, 22–24 | §§11, 19 | Candidato no notebook; convite, validação, manuscrito e depósito final pendentes |

## 7. Saídas e testes

`results/` recebe as evidências da EDA com prefixo `eda_` (incluindo `eda_resultados.zip`), e as evidências dos experimentos com seus nomes originais (incluindo `resultados_experimentos_profundidade.zip`). Não é criada nenhuma subpasta adicional. `results/metadados.json` registra a fonte, parâmetros, ambiente, bibliotecas, dispositivo, status do modelo fundacional e limitações. Os ZIPs incluem apenas os arquivos da respectiva etapa, não o Excel. A licença do código e o depósito público com DOI ainda precisam ser definidos pela equipe.

Execute as verificações automatizadas na raiz:

```bash
python -m unittest discover -s tests -v
```

Os testes utilizam pequenos dados artificiais apenas para conferir invariantes do código (não para gerar resultados científicos). A preparação migrada foi conferida com a planilha real: 4.937 registros analíticos, 528 profundos e as mesmas 40.590 linhas de alocação de folds do notebook anterior. Os resultados científicos devem ser produzidos no ambiente da equipe. A identidade das unidades, a independência entre campanhas de publicações diferentes e a adequação científica do limiar permanecem pendentes.

### Verificação desta migração

A EDA e os folds foram executados com a planilha real. Os quatro CSVs `auditoria_base.csv`, `base_analitica_ids.csv`, `folds_ids.csv` e `resumo_folds.csv` coincidiram com os da execução anterior. Foram executadas 54 avaliações externas (cinco regressores tradicionais e mediana × três folds × três cenários), sem falhas, e os 47 ajustes registrados no CSV histórico disponível apresentaram as mesmas previsões e MAE dentro da precisão numérica. Os quatro testes automatizados passaram. A análise independente por CSV também foi executada. O TabPFN foi desativado **somente no teste local**, por indisponibilidade da biblioteca; permanece habilitado por padrão no projeto entregue. A validação ocorreu com Python 3.13.5 e scikit-learn 1.8.0 já instalados; o ambiente fixado no `requirements.txt` (scikit-learn 1.6.1, como no notebook original) não foi reinstalado nem testado integralmente. O pacote de código é entregue sem dados brutos e sem resultados de treinamento para não misturar execuções; gere as saídas no ambiente escolhido. O pacote de validação separado, quando utilizado, contém resultados reais tradicionais, não a comparação completa com o modelo fundacional.
