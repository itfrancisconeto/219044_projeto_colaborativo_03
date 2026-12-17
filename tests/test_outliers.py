"""Verifica a sinalização e exclusão rastreável de valores extremos."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import pandas as pd
import matplotlib.pyplot as plt
from src.config import criar_contexto
from src import dados


class TesteOutliers(TestCase):
    def test_exclusao_nas_duas_camadas(self):
        with TemporaryDirectory() as pasta:
            c = criar_contexto(Path(pasta))
            c['USAR_FILTRO_UNIDADES'] = False
            y = [0., 1., 2., 3., 100., 100.]
            camada = pd.Series(['Superficial', 'Profunda'] * 3)
            df = pd.DataFrame({col: [1.] * 6 for col in c['PREDITORES']})
            df[c['sup']] = [0, 20] * 3
            df[c['inf']] = [10, 30] * 3
            df['ID'] = range(1, 7)
            df['Title'] = [str(i) for i in range(6)]
            df['abundance_numeric'] = df['abundance_corrected'] = y
            df['CF'] = 1.
            c.update(dados=df, valores=df.copy(), grupo=pd.Series(['E1'] * 6),
                     QUANTIL_OUTLIERS=.6,
                     classificar_profundidade=lambda *args: camada,
                     salvar_figura=lambda nome: plt.close())
            with patch.object(dados, 'display'):
                dados.analisar_alvo(c)
                dados.consolidar(c)
            self.assertEqual(c['base'].ID.tolist(), [1, 2, 3, 4])
            self.assertEqual(c['auditoria_base'].loc[c['auditoria_base'].excluido_por_outlier, 'ID'].tolist(), [5, 6])
            self.assertEqual(set(c['auditoria_base'].loc[c['auditoria_base'].excluido_por_outlier, 'camada']), {'Superficial', 'Profunda'})
            self.assertEqual(len(c['dados']), 6)
            self.assertTrue((c['Y'] == 0).any())
            self.assertEqual(set(pd.read_csv(c['PASTA']/'eda_outliers_abundancia_corrigida.csv').ID), {5, 6})
