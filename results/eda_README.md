# EDA — microplásticos no solo por profundidade

Fonte: Wu et al. (2026), https://doi.org/10.5281/zenodo.20806151, v1, CC BY 4.0. Preprint: https://doi.org/10.5194/essd-2026-536.

1. Obtenha o Excel no Zenodo ou use o arquivo local documentado em eda_metadados.json. Confira MD5 e SHA-256. O arquivo bruto não está incluído.
2. Em ambiente local, instale as dependências com `pip install -r requirements.txt` (na raiz do projeto); no Colab, abra o notebook e faça upload do Excel se solicitado.
3. Execute todas as células em ordem. Os resultados da EDA são salvos em results/ com prefixo eda_.
4. Consulte eda_dicionario_information.csv, eda_esquema_characteristics.csv e eda_metadados.json para interpretar as tabelas. As regras de classificação estão na seção 4 e os folds na seção 5.
5. Não interprete valores numéricos como itens/kg sem auditoria de unidade. Os folds são preliminares e não há resultados de regressão. Licença do código e depósito final a definir pela equipe.

CSV UTF-8, JSON e PNG. Os IDs referenciam o arquivo de origem identificado pelos hashes. Citar os autores da base e preprint, além das fontes primárias quando aplicável.
