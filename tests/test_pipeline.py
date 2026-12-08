"""Verificações de configuração e invariantes do protocolo, sem resultados científicos."""
import os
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
        self.assertEqual(len(c['PREDITORES']), 7)
        self.assertNotIn('Latitude', c['PREDITORES'])
        self.assertTrue(c['EXECUTAR_TABPFN'])

    def test_folds_e_cenarios(self):
        """Os testes são idênticos e não compartilham publicações com o treino."""
        c = self.ctx
        base = pd.DataFrame([{'ID':f'{g}-{i}', 'grupo':g, 'camada':camada}
            for g in range(6) for i,camada in enumerate(['Superficial','Superficial','Profunda'])])
        c.update(
            base=base,
            G=base.grupo,
            N_SUPERFICIAIS=6,
            N_PROFUNDOS=2
        )

        dados.definir_folds(c)
        for fold in range(1,4):
            ss = {s:(treino,teste) for f,s,treino,teste in c['splits'] if f==fold}
            a,b,k = [ss[s][0] for s in 'ABC']
            t = ss['A'][1]
            self.assertEqual(len(a),len(k))
            self.assertEqual(len(a), 6)
            self.assertEqual(len(b), 8)
            self.assertEqual(len(k), 6)
            self.assertTrue(set(a).issubset(b))
            self.assertTrue(set(k).issubset(b))
            self.assertTrue(base.iloc[a].camada.eq('Superficial').all())
            self.assertTrue(base.iloc[t].camada.eq('Profunda').all())
            for treino,teste in ss.values():
                np.testing.assert_array_equal(t,teste)
                self.assertFalse(set(base.iloc[treino].grupo) & set(base.iloc[teste].grupo))
        self.assertTrue(c['aloc'].query("cenario == 'A' and papel == 'teste'").ID.is_unique)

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
