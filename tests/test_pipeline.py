"""Verificações de configuração e invariantes do protocolo, sem resultados científicos."""
import os
import json
os.environ.setdefault('MPLBACKEND', 'Agg')
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch
import numpy as np
import pandas as pd
from src.config import criar_contexto, compactar_resultados
from src import dados, modelos, analise


class TestePipeline(TestCase):
    """Testa pontos críticos sem depender do Excel ou dos pesos TabPFN."""
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ctx = criar_contexto(Path(self.tmp.name))

    def test_configuracao(self):
        """Confere caminhos e parâmetros originais do experimento."""
        c = self.ctx
        self.assertEqual(c['ARQUIVO'].parent.name, 'data')
        self.assertEqual(c['RESULTADOS'].name, 'results')
        self.assertEqual((c['SEED'], c['LIMIAR'], c['K_EXTERNO'], c['K_INTERNO']), (42,20,3,2))
        self.assertEqual(c['ALVO'], 'abundance_corrected')
        self.assertEqual(len(c['PREDITORES']), 9)
        self.assertIn('Latitude', c['PREDITORES'])
        self.assertIn('Longitude', c['PREDITORES'])
        self.assertEqual(c['EXECUTAR_TABPFN'], c['MODELOS_ATIVOS']['TabPFN_v2'])
        self.assertTrue(c['USAR_BLOCOS_MODELOS_TRADICIONAIS'])
        self.assertEqual(c['TRADICIONAIS_MAX_REGISTROS'], 500)
        self.assertEqual(c['TABPFN_MAX_REGISTROS'], 500)
        self.assertEqual(c['TABPFN_AGREGACAO'], 'mean')
        self.assertEqual(set(c['CENARIOS_ATIVOS']), set('ABC'))
        self.assertTrue(all(isinstance(v, bool) for v in c['CENARIOS_ATIVOS'].values()))

    def test_folds_e_cenarios(self):
        """Os testes são idênticos e não compartilham publicações com o treino."""
        c = self.ctx
        base = pd.DataFrame([{'ID':f'{g}-{i}', 'grupo':g, 'camada':camada}
            for g in range(6) for i,camada in enumerate(['Superficial','Superficial','Profunda'])])
        c.update(
            base=base,
            G=base.grupo
        )

        c['CENARIOS_ATIVOS'] = dict.fromkeys('ABC', True)
        dados.definir_folds(c)
        for fold in range(1,4):
            ss = {s:(treino,teste) for f,s,treino,teste in c['splits'] if f==fold}
            a,b,k = [ss[s][0] for s in 'ABC']
            t = ss['A'][1]
            self.assertEqual(len(a),len(k))
            livre = ~base.grupo.isin(base.iloc[t].grupo)
            superficiais = base.index[livre & base.camada.eq('Superficial')]
            profundos = base.index[livre & base.camada.eq('Profunda')]
            self.assertEqual(set(a), set(superficiais))
            self.assertEqual(set(b), set(superficiais) | set(profundos))
            self.assertEqual(set(k) & set(profundos), set(profundos))
            self.assertEqual(len(a), 8)
            self.assertEqual(len(b), 12)
            self.assertEqual(len(k), 8)
            self.assertTrue(set(a).issubset(b))
            self.assertTrue(set(k).issubset(b))
            self.assertTrue(base.iloc[a].camada.eq('Superficial').all())
            self.assertTrue(base.iloc[t].camada.eq('Profunda').all())
            for treino,teste in ss.values():
                np.testing.assert_array_equal(t,teste)
                self.assertFalse(set(base.iloc[treino].grupo) & set(base.iloc[teste].grupo))
        self.assertTrue(c['aloc'].query("cenario == 'A' and papel == 'teste'").ID.is_unique)

    def test_somente_cenario_a(self):
        """A padrão preserva os mesmos testes e usa todas as superficiais elegíveis."""
        c = self.ctx
        base = pd.DataFrame([{'ID':f'{g}-{i}', 'grupo':g, 'camada':camada}
            for g in range(6) for i,camada in enumerate(['Superficial','Superficial','Profunda'])])
        c.update(base=base, G=base.grupo)
        c['CENARIOS_ATIVOS'] = {'A': True, 'B': False, 'C': False}
        dados.definir_folds(c)
        a = [(f,treino.copy(),teste.copy()) for f,_,treino,teste in c['splits']]
        self.assertEqual(len(a), 3)
        self.assertEqual(set(c['aloc'].cenario), {'A'})
        self.assertEqual(set(c['aloc'].query("papel == 'teste'").ID), set(base.loc[base.camada.eq('Profunda'),'ID']))
        for _,treino,teste in a:
            livre = ~base.grupo.isin(base.iloc[teste].grupo)
            self.assertEqual(set(treino), set(base.index[livre & base.camada.eq('Superficial')]))
            self.assertFalse(set(base.iloc[treino].grupo) & set(base.iloc[teste].grupo))
        c['CENARIOS_ATIVOS'] = dict.fromkeys('ABC', True)
        dados.definir_folds(c)
        for (f,t0,v0), (f1,_,t1,v1) in zip(a, [s for s in c['splits'] if s[1]=='A']):
            self.assertEqual(f, f1)
            np.testing.assert_array_equal(t0,t1)
            np.testing.assert_array_equal(v0,v1)
        c['CENARIOS_ATIVOS'] = dict.fromkeys('ABC', False)
        with self.assertRaisesRegex(ValueError, 'Nenhum cenário habilitado'):
            dados.definir_folds(c)

    def test_analise_somente_a(self):
        """Gera resultados em A, sem diferenças fictícias ou arquivos antigos de B/C."""
        c = self.ctx
        c['metricas'] = pd.DataFrame([dict(modelo='RF',fold=f,cenario='A',MAE=3.,RMSE=3.,R2=0.,MAE_estudo=3.,
            tempo_treino_s=1.,tempo_pred_s=.1) for f in [1,2,3]])
        c['previsoes'] = pd.DataFrame([dict(modelo='RF',fold=f,cenario='A',grupo=str(f),abundance_corrected=10.,previsto=7.)
            for f in [1,2,3]])
        analise.resumir(c); analise.comparar_publicacoes(c)
        self.assertEqual(set(c['resumo'].cenario), {'A'})
        self.assertTrue(c['deltas'].empty)
        for nome in ['diferencas_pareadas.csv','diferencas_por_estudo.csv']:
            t = pd.read_csv(c['RESULTADOS']/nome)
            self.assertTrue(t.empty)
            self.assertNotIn('B_menos_A', t.columns)
            self.assertNotIn('C_menos_A', t.columns)

    def test_sensibilidade_sem_b(self):
        """RF usa apenas intervalos de publicações fora do teste, sem depender de B."""
        c = self.ctx
        sup, inf = c['sup'], c['inf']
        base = pd.DataFrame({'grupo':['treino','treino','teste'], 'camada':['Superficial','Profunda','Profunda']})
        X = pd.DataFrame({col:[0,0,0] for col in c['PREDITORES']})
        X[sup], X[inf] = [0,20,30],[10,30,40]
        modelo = Mock()
        modelo.predict.side_effect = lambda x: np.ones(len(x))
        treino, teste = np.array([0]),np.array([2])
        c.update(base=base, G=base.grupo, X=X, Y=pd.Series([1.,1.,1.]), splits=[(1,'A',treino,teste)],
                 interpretaveis={(1,'A','RF'):(modelo,treino,teste)})
        modelos.interpretar(c)
        self.assertFalse(c['imp'].empty)
        self.assertEqual(list(zip(c['sens'].superior_cm,c['sens'].inferior_cm)), [(20,30)])
        c['interpretaveis'] = {}
        modelos.interpretar(c)
        self.assertTrue(pd.read_csv(c['RESULTADOS']/'sensibilidade_profundidade.csv').empty)

    def test_configuracao_tabpfn_cpu(self):
        """Verifica a configuração econômica do TabPFN na CPU."""
        modelos.preparar_modelos(self.ctx)

        modulo = Mock()
        torch_mock = Mock()

        with patch.dict(sys.modules, {
            'tabpfn': modulo,
            'torch': torch_mock
        }), patch.object(modelos, 'version', return_value='2.0.9'):

            self.ctx['criar_tabpfn']()

        torch_mock.set_num_threads.assert_called_once_with(2)

        modulo.TabPFNRegressor.assert_called_once_with(
            device='cpu',
            n_estimators=1,
            random_state=42,
            ignore_pretraining_limits=False,
            fit_mode='low_memory',
            memory_saving_mode=True,
            n_jobs=1
        )

    def test_tabpfn_blocos(self):
        """Verifica cobertura, limite, agregação, integração e ausência de vazamento."""
        c = self.ctx
        c['EXECUTAR_TABPFN'] = True
        c['MODELOS_ATIVOS']['TabPFN_v2'] = True
        c['MODELOS_ATIVOS']['Mediana'] = True
        treino = np.arange(1201)
        teste = np.arange(1201, 1234)
        base = pd.DataFrame({'ID':np.arange(1234), 'grupo':np.r_[np.zeros(1201),np.ones(33)],
                             c['ALVO']:np.arange(1234, dtype=float)})
        X = base[['ID']]
        Y = base[c['ALVO']]
        vistos, lotes = [], []

        class ModeloSimulado:
            def fit(self, x, y):
                vistos.append(x.index.to_numpy().copy())
                self.valor = float(y.mean())
                return self

            def predict(self, x):
                lotes.append(x.index.to_numpy().copy())
                return np.full(len(x), self.valor)

        c.update(X=X, Y=Y, G=base.grupo, base=base, splits=[(1,'A',treino,teste)],
                 pipeline=lambda modelo:modelo, criar_tabpfn=ModeloSimulado,
                 modelos_tradicionais=lambda:{})
        modelos.treinar(c)
        self.assertEqual(len(vistos), 3)
        self.assertLessEqual(max(map(len,vistos)), 500)
        np.testing.assert_array_equal(np.sort(np.concatenate(vistos)), treino)
        for i in range(0,len(lotes),3):
            np.testing.assert_array_equal(np.concatenate(lotes[i:i+3]), teste)
        self.assertLessEqual(max(map(len,lotes)), 16)
        p = c['previsoes'].query("modelo == 'TabPFN_v2'")
        esperado = np.mean([Y.iloc[b].mean() for b in vistos])
        np.testing.assert_allclose(p.previsto, esperado)
        m = c['metricas'].query("modelo == 'TabPFN_v2'").iloc[0]
        self.assertEqual((m.n_treino,m.n_teste,m.ajustes), (1201,33,3))
        self.assertEqual(json.loads(m.parametros)['tamanhos_blocos'], [401,400,400])
        self.assertTrue(c['falhas_modelo'].empty)
        anteriores = [v.copy() for v in vistos]
        vistos.clear()
        modelos.prever_tabpfn_blocos(c, treino, teste, 1)
        for a,b in zip(anteriores,vistos):
            np.testing.assert_array_equal(a,b)

    def test_tabpfn_bloco_com_falha(self):
        """Uma falha invalida o ensemble, sem agregar blocos parciais."""
        c = self.ctx
        c.update(X=pd.DataFrame({'x':np.arange(4)}), Y=pd.Series(np.arange(4)),
                 TABPFN_MAX_REGISTROS=2, pipeline=lambda modelo:modelo)
        primeiro = Mock()
        primeiro.predict.return_value = np.array([1.])
        segundo = Mock()
        segundo.fit.side_effect = RuntimeError('falha simulada')
        c['criar_tabpfn'] = Mock(side_effect=[primeiro, segundo])
        with self.assertRaisesRegex(RuntimeError, 'falha simulada'):
            modelos.prever_tabpfn_blocos(c, np.arange(3), np.array([3]), 1)

    def test_analise_e_pacotes(self):
        """Confere resumo, diferenças pareadas e separação dos arquivos FAIR."""
        c = self.ctx
        c['metricas'] = pd.DataFrame([dict(modelo='RF',fold=f,cenario=s,MAE=e,RMSE=e,R2=0.,MAE_estudo=e,
            tempo_treino_s=1.,tempo_pred_s=.1) for f in [1,2,3] for s,e in zip('ABC',[3.,2.,1.])])
        c['previsoes'] = pd.DataFrame([dict(modelo='RF',fold=f,cenario=s,grupo=str(f),abundance_corrected=10.,previsto=10.-e)
            for f in [1,2,3] for s,e in zip('ABC',[3.,2.,1.])])
        analise.resumir(c); analise.comparar_publicacoes(c)
        self.assertTrue(c['deltas']['B_menos_A'].eq(-1).all())
        self.assertTrue(c['deltas']['C_menos_A'].eq(-2).all())
        p=c['RESULTADOS']; (p/'eda_teste.csv').write_text('valor\n1\n')
        from zipfile import ZipFile
        with ZipFile(compactar_resultados(p,eda=True)) as z:
            self.assertEqual(z.namelist(), ['eda_teste.csv'])
        with ZipFile(compactar_resultados(p)) as z:
            self.assertIn('resumo_metricas.csv',z.namelist())
            self.assertNotIn('eda_teste.csv',z.namelist())

    def test_blocos_tradicionais(self):
        from sklearn.dummy import DummyRegressor

        X = pd.DataFrame({'x': np.arange(1201)})
        y = pd.Series(np.arange(1201, dtype=float))

        modelo = modelos.EnsembleTradicional(
            DummyRegressor(strategy='mean'), 500, 43
        ).fit(X, y)

        blocos = np.array_split(
            np.random.default_rng(43).permutation(len(X)), 3
        )

        esperado = np.mean([y.iloc[b].mean() for b in blocos])

        self.assertEqual(modelo.tamanhos_blocos_, [401, 400, 400])
        np.testing.assert_allclose(
            modelo.predict(X.iloc[:10]), esperado
        )
