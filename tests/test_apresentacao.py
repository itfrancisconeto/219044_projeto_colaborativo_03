"""Verifica a apresentação sem treinar modelos ou alterar resultados científicos."""
import os
os.environ.setdefault('MPLBACKEND', 'Agg')
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import pandas as pd
from src import apresentacao, modelos, analise
from src.config import criar_contexto


class TesteApresentacao(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ctx = criar_contexto(Path(self.tmp.name))

    def selecionar(self, modelos, cenarios):
        self.ctx['MODELOS_ATIVOS'] = {m: m in modelos for m in apresentacao.ROTULOS}
        self.ctx['EXECUTAR_TABPFN'] = 'TabPFN_v2' in modelos
        self.ctx['CENARIOS_ATIVOS'] = {c: c in cenarios for c in 'ABC'}

    def textos(self):
        with patch.object(apresentacao, 'display') as mostrar:
            for etapa in ('configuracao','cenarios','modelos','treinamento','interpretabilidade','rastreabilidade'):
                apresentacao.descrever(self.ctx, etapa)
        return '\n'.join(c.args[0].data for c in mostrar.call_args_list)

    def test_textos_somente_selecionados(self):
        self.selecionar(['Mediana','XGBoost'], ['A'])
        texto = self.textos()
        for nome in ('Mediana','XGBoost','Cenário A:'):
            self.assertIn(nome, texto)
        for nome in ('Random Forest','LightGBM','CatBoost','MLP','TabPFN','Cenário B:','Cenário C:'):
            self.assertNotIn(nome, texto)
        with patch('builtins.print') as imprimir:
            modelos.preparar_modelos(self.ctx)
        imprimir.assert_called_once_with('Modelos:', ['Mediana','XGBoost'])
        self.selecionar(['RF','TabPFN_v2'], ['B','C'])
        texto = self.textos()
        for nome in ('Random Forest','TabPFN v2','Cenário B:','Cenário C:'):
            self.assertIn(nome, texto)
        for nome in ('Mediana','XGBoost','LightGBM','CatBoost','MLP','Cenário A:'):
            self.assertNotIn(nome, texto)

    def test_pares_somente_disponiveis(self):
        for cenarios in (['A'], ['A','B'], ['A','C'], ['B','C'], ['A','B','C']):
            p = pd.DataFrame({c:[i+1.] for i,c in enumerate(cenarios)}, index=pd.Index(['RF'],name='modelo'))
            pares = analise.diferencas_pareadas(p.copy())
            esperadas = {f'{c}_menos_A' for c in cenarios if c != 'A' and 'A' in cenarios}
            self.assertEqual({c for c in pares.columns if '_menos_' in c}, esperadas)
            self.assertEqual(pares.empty, not esperadas)
            resumo = p.stack().rename('MAE_mean').rename_axis(['modelo','cenario']).reset_index()
            with patch.object(apresentacao, 'display'), patch.object(apresentacao.plt,'show'):
                deltas = apresentacao.comparar_mudancas(resumo)
            self.assertEqual(set(deltas.columns), {f'{c} vs A (%)' for c in cenarios if c != 'A' and 'A' in cenarios})

    def test_sintese_e_graficos(self):
        sens = pd.DataFrame(columns=['modelo','cenario','fold','mediana_prevista'])
        for ativos, cenarios in ((['Mediana','XGBoost'],['A']), (['RF','TabPFN_v2'],['A']),
                                  (['LightGBM'],['B','C']), (['MLP'],['C'])):
            self.selecionar(ativos, cenarios)
            resumo = pd.DataFrame([dict(modelo=m,cenario=c,MAE_mean=float(i+1),R2_mean=.1)
                                  for i,m in enumerate(ativos) for c in cenarios])
            with patch.object(apresentacao,'display') as mostrar:
                apresentacao.sintetizar_evidencias(self.ctx,resumo,pd.DataFrame(),sens)
            texto = mostrar.call_args.args[0].data
            for nome in set(apresentacao.ROTULOS)-set(ativos):
                self.assertNotIn(apresentacao.ROTULOS[nome],texto)
                self.assertNotIn(nome if nome != 'RF' else ' RF ', texto)
            for c in set('ABC')-set(cenarios):
                self.assertNotIn(f'cenário {c}',texto)
            titulos = []
            def capturar():
                ax = apresentacao.plt.gca()
                titulos.append(ax.get_title())
                self.assertTrue(set(t.get_text() for t in ax.get_xticklabels()) <= set(ativos))
            with patch.object(apresentacao.plt,'show',side_effect=capturar):
                apresentacao.grafico_generalizacao(resumo)
                apresentacao.grafico_cenarios(resumo)
            self.assertEqual(len(titulos),len(cenarios)+1)
            for titulo in titulos:
                if 'MLP' not in ativos:
                    self.assertNotIn('MLP',titulo)
                for c in set('ABC')-set(cenarios):
                    self.assertNotIn(f'cenário {c}',titulo)

    def test_sintese_filtra_e_rejeita_configuracao_antiga(self):
        self.selecionar(['XGBoost'],['A'])
        pasta = self.ctx['RESULTADOS']
        meta = {'modelos_ativos': self.ctx['MODELOS_ATIVOS'].copy(),
                'cenarios_ativos': self.ctx['CENARIOS_ATIVOS'].copy(), 'folds_externos':3}
        (pasta/'metadados.json').write_text(json.dumps(meta))
        pd.DataFrame([dict(modelo=m,cenario=c,fold=f,MAE=2.,RMSE=3.,R2=.1,tempo_treino_s=1.,tempo_pred_s=.1)
                      for m in ['XGBoost','MLP'] for c in ['A','B'] for f in range(1,4)]).to_csv(pasta/'metricas_folds.csv',index=False)
        pd.DataFrame([dict(modelo='RF',cenario='A',fold=1)]).to_csv(pasta/'sensibilidade_profundidade.csv',index=False)
        _, metricas, completas, resumo, sens = apresentacao.carregar_sintese(self.ctx)
        self.assertEqual(set(resumo.modelo),{'XGBoost'})
        self.assertEqual(set(resumo.cenario),{'A'})
        self.assertEqual(len(metricas),3)
        self.assertEqual(len(completas),3)
        self.assertTrue(sens.empty)
        self.selecionar(['MLP'],['A'])
        with self.assertRaisesRegex(ValueError,'seleção atual'):
            apresentacao.carregar_sintese(self.ctx)

    def test_notebook_sem_mencoes_fixas(self):
        notebook = Path(__file__).resolve().parents[1]/'notebooks'/'Microplasticos_Solo_Experimentos_Profundidade_CPU_v2.ipynb'
        n = json.loads(notebook.read_text())
        fontes = '\n'.join(''.join(c['source']) for c in n['cells'] if c['cell_type'] == 'code')
        for nome in ('TabPFN','MLP','Random Forest','XGBoost','LightGBM','CatBoost','cenário A','cenário B','cenário C','Cenário A','Cenário B','Cenário C'):
            self.assertNotIn(nome,fontes)
        textos = '\n'.join(''.join(c['source']) for c in n['cells'] if c['cell_type'] == 'markdown')
        self.assertIn('| Marco | Tarefa | Evidência | Situação |',textos)
        for i in range(1, 29):
            self.assertEqual(textos.count(f'| T{i:02d} |'), 1)
        self.assertNotIn('Atividade do professor', textos)
        self.assertNotIn('Slides (páginas)', textos)

    def test_comparacao_pareada_publicacoes(self):
        """T17 — pares idênticos, peso igual por estudo e teste de sinais condicional."""
        self.selecionar(['Mediana','RF'], ['A'])
        p = pd.DataFrame([dict(ID=i, grupo=g, fold=f, cenario='A', modelo=m,
                               abundance_corrected=10., previsto=10.+erro)
                          for i,g,f,e in [(1,'E1',1,1.),(2,'E1',1,3.),(3,'E2',2,2.),(4,'E3',3,4.)]
                          for m,erro in [('Mediana',e),('RF',0.)]])
        arquivo = self.ctx['RESULTADOS']/'previsoes.csv'
        p.to_csv(arquivo,index=False)
        resumo = pd.DataFrame({'modelo':['Mediana','RF'],'cenario':['A','A']})
        with patch.object(apresentacao,'display'):
            tabela = apresentacao.comparar_publicacoes_pareadas(self.ctx,resumo)
        r = tabela.iloc[0]
        self.assertEqual(r['publicações'],3)
        self.assertEqual(r['B menor'],3)
        self.assertAlmostEqual(r['delta médio A-B'],8/3)
        self.assertAlmostEqual(r['p condicional'],.25)
        self.assertAlmostEqual(r['p Holm condicional'],.25)
        p.iloc[:-1].to_csv(arquivo,index=False)
        with self.assertRaisesRegex(ValueError,'mesmos IDs'):
            apresentacao.comparar_publicacoes_pareadas(self.ctx,resumo)
