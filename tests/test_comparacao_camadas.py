"""Avaliação complementar com os mesmos ajustes, sem vazamento."""
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import pandas as pd
from src import dados, modelos, analise
from src.config import criar_contexto


class TesteComparacaoCamadas(TestCase):
    def test_mesmos_ajustes_e_publicacoes(self):
        with TemporaryDirectory() as tmp:
            c = criar_contexto(Path(tmp))
            c['CENARIOS_ATIVOS'] = dict(A=True, B=False, C=False)
            c['MODELOS_ATIVOS'] = {m: m in ('Mediana', 'TabPFN_v2') for m in c['MODELOS_ATIVOS']}
            c['EXECUTAR_TABPFN'] = True
            c['TABPFN_MAX_REGISTROS'] = 5
            c['TABPFN_LOTE'] = 3
            base = pd.DataFrame([{'ID':f'{g}-{i}', 'grupo':g, 'camada':camada,
                                  c['ALVO']:float(g+i)} for g in range(6)
                                 for i,camada in enumerate(['Superficial','Superficial','Profunda'])])
            base.loc[len(base)] = ['extra', 99, 'Superficial', 1.]
            c.update(base=base, G=base.grupo, X=base[[c['ALVO']]], Y=base[c['ALVO']])
            dados.definir_folds(c)
            originais = [(f,t.copy(),v.copy()) for f,_,t,v in c['splits']]
            for f, treino, teste in originais:
                sup = c['testes_superficiais'][f]
                self.assertEqual(len(sup), 4)
                self.assertEqual(set(base.iloc[sup].grupo), set(base.iloc[teste].grupo))
                self.assertFalse(set(base.iloc[treino].grupo) & set(base.iloc[sup].grupo))
                self.assertTrue(base.iloc[sup].camada.eq('Superficial').all())
            ajustes, lotes = [], []
            class ModeloSimulado:
                def fit(self, x, y):
                    ajustes.append(x.index.to_numpy().copy())
                    self.valor = y.mean()
                    return self
                def predict(self, x):
                    lotes.append(x.index.to_numpy().copy())
                    return np.full(len(x), self.valor)
            c.update(pipeline=lambda m:m, criar_tabpfn=ModeloSimulado, modelos_tradicionais=lambda:{})
            modelos.treinar(c)
            self.assertEqual(len(ajustes), 6)  # dois blocos por fold, não quatro
            self.assertEqual(len(c['metricas']), 6)
            self.assertEqual(len(c['metricas_superficiais']), 6)
            self.assertEqual(len(c['previsoes']), 12)
            self.assertEqual(len(c['previsoes_superficiais']), 24)
            self.assertTrue(c['falhas_modelo'].empty)
            for f, treino, teste in originais:
                p = c['previsoes'].query("fold == @f and modelo == 'TabPFN_v2'")
                pred_original, *_ = modelos.prever_tabpfn_blocos(c, treino, teste, f)
                np.testing.assert_allclose(p.previsto, pred_original)
                sup = c['previsoes_superficiais'].query("fold == @f and modelo == 'TabPFN_v2'")
                self.assertEqual(set(sup.ID), set(base.iloc[c['testes_superficiais'][f]].ID))
            analise.comparar_camadas(c)
            self.assertEqual(len(c['comparacao_camadas']), 6)
            pares = pd.read_csv(c['RESULTADOS']/'comparacao_camadas_publicacoes.csv')
            self.assertEqual(len(pares), 12)
            self.assertTrue(pares.n_superficial.eq(2).all())
            self.assertTrue(pares.n_profundo.eq(1).all())
            c['MODELOS_ATIVOS']['TabPFN_v2'] = False
            analise.comparar_camadas(c)
            self.assertEqual(set(c['comparacao_camadas'].modelo), {'Mediana'})
            c['CENARIOS_ATIVOS'] = dict(A=False, B=True, C=False)
            dados.definir_folds(c)
            self.assertFalse(c['testes_superficiais'])
            analise.comparar_camadas(c)
            self.assertTrue(c['comparacao_camadas'].empty)
            self.assertFalse((c['RESULTADOS']/'resumo_comparacao_camadas.csv').exists())
