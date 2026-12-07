"""
Testes automatizados dos módulos do T11 (ECG sintético).

Cobrem: geração dos sinais, filtragem, segmentação, normalização, detecção dos
picos R, extracção de características, separação por doente, métricas,
intervalos de confiança e reprodutibilidade.

Executar (na pasta do app.py):
    python -m unittest -v test_pipeline        # só precisa da biblioteca padrão
    pytest -v test_pipeline.py                 # opcional, se o pytest estiver instalado

O app.py mistura lógica e interface Streamlit; por isso as funções são carregadas
sem executar a interface (ver carregar_funcoes).
"""
import os
import sys
import unittest
from unittest.mock import MagicMock

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd


def carregar_funcoes():
    """Executa só a parte do app.py anterior ao cabeçalho da interface."""
    st = MagicMock()
    st.cache_data = lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))
    st.session_state = {}
    sys.modules["streamlit"] = st
    caminho = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")
    with open(caminho, encoding="utf-8") as f:
        fonte = f.read()
    corte = fonte.index("# CABEÇALHO")
    ns = {"__name__": "app_funcoes", "__file__": caminho}
    exec(compile(fonte[:corte], caminho, "exec"), ns)
    return ns


A = carregar_funcoes()
FS = 250


def pico(t, centro, sigma=0.014):
    return np.exp(-0.5 * ((t - centro) / sigma) ** 2)


def amplitude_em(y, t, freq, ini, fim):
    """Amplitude da componente de frequência 'freq' no intervalo [ini, fim)."""
    m = (t >= ini) & (t < fim)
    s, c = np.sin(2 * np.pi * freq * t[m]), np.cos(2 * np.pi * freq * t[m])
    return float(np.hypot(2 * np.mean(y[m] * s), 2 * np.mean(y[m] * c)))


def trem_de_picos(instantes, duracao, fs=FS):
    t = np.arange(int(duracao * fs)) / fs
    return t, sum(pico(t, b) for b in instantes)


def parametros_dataset(**alterar):
    p = dict(n_pessoas=40, prevalencia=0.5, duracao=20, fs=FS, semente=7,
             ruido=0.035, deriva=0.08, rede=0.025, n_art=2, amp_art=0.5,
             variab_ganho=0.3, low=0.5, high=40, ordem=4, notch=True,
             janela_s=4.0, sobreposicao=0.0,
             normalizacao="Z-score por registo (doente)",
             grupos=tuple(A["GRUPOS_FEAT"]))
    p.update(alterar)
    return p


class TesteGeracao(unittest.TestCase):
    def test_dimensoes_e_batimentos(self):
        rng = np.random.default_rng(1)
        t, s, bats = A["gerar_registo"](0, rng, FS, 30, 0.035, 0.08, 0.025, 2, 0.5, 1.0)
        self.assertEqual(len(t), 7500)          # 250 Hz × 30 s
        self.assertEqual(len(s), 7500)
        self.assertTrue(np.all(np.diff(bats) > 0))
        self.assertTrue(bats[0] >= 0 and bats[-1] < 30)

    def test_mesma_semente_mesmo_sinal(self):
        def gerar(sem):
            return A["gerar_registo"](1, np.random.default_rng(sem), FS, 20,
                                      0.035, 0.08, 0.025, 2, 0.5, 1.0)
        a, b, c = gerar(5), gerar(5), gerar(6)
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(a[2], b[2])
        self.assertFalse(np.array_equal(a[1], c[1]))

    def test_padrao_b_tem_frequencia_cardiaca_maior(self):
        def fc_media(rot):
            v = []
            for sem in range(20):
                _, _, bats = A["gerar_registo"](rot, np.random.default_rng(sem), FS, 30,
                                                0.035, 0.08, 0.025, 0, 0.5, 1.0)
                v.append(60 / np.mean(np.diff(bats)))
            return np.mean(v)
        self.assertGreater(fc_media(1), fc_media(0) + 10)

    def test_interferencia_50hz_aparece_no_espectro(self):
        from scipy.signal import welch

        def p50(rede):
            _, s, _ = A["gerar_registo"](0, np.random.default_rng(3), FS, 30,
                                         0.0, 0.0, rede, 0, 0.0, 1.0)
            f, p = welch(s, fs=FS, nperseg=1024)
            return p[(f >= 49) & (f <= 51)].sum()
        self.assertGreater(p50(0.2), 100 * p50(0.0))


class TesteFiltragem(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(60 * FS) / FS
        self.x = (np.sin(2 * np.pi * 0.1 * self.t) + np.sin(2 * np.pi * 10 * self.t)
                  + np.sin(2 * np.pi * 50 * self.t))

    def amp(self, y, f):
        return amplitude_em(y, self.t, f, 15, 45)  # zona central: sem efeitos de borda

    def test_passa_banda_remove_deriva_e_conserva_10hz(self):
        y = A["filtrar_ecg"](self.x, FS, 0.5, 40, 4, False)
        self.assertLess(self.amp(y, 0.1), 0.05)
        self.assertAlmostEqual(self.amp(y, 10), 1.0, delta=0.05)
        self.assertLess(self.amp(y, 50), 0.2)

    def test_notch_actua_quando_o_passa_banda_deixa_passar_50hz(self):
        sem = A["filtrar_ecg"](self.x, FS, 0.5, 80, 4, False)
        com = A["filtrar_ecg"](self.x, FS, 0.5, 80, 4, True)
        self.assertGreater(self.amp(sem, 50), 0.9)
        self.assertLess(self.amp(com, 50), 0.05)
        self.assertAlmostEqual(self.amp(com, 10), 1.0, delta=0.05)

    def test_corte_superior_limitado_a_nyquist(self):
        y = A["filtrar_ecg"](self.x[:5000], 125, 0.5, 100, 4, True)  # 100 Hz > Nyquist
        self.assertTrue(np.all(np.isfinite(y)))
        self.assertEqual(len(y), 5000)


class TesteSegmentacaoENormalizacao(unittest.TestCase):
    def test_numero_e_tamanho_das_janelas(self):
        x = np.arange(7500, dtype=float)
        sem = A["segmentar"](x, FS, 4.0, 0.0)
        com = A["segmentar"](x, FS, 4.0, 0.5)
        self.assertEqual(len(sem), 7)           # 7500 // 1000
        self.assertEqual(len(com), 14)          # (7500 − 1000) / 500 + 1
        self.assertTrue(all(len(j) == 1000 for j in sem + com))
        np.testing.assert_array_equal(sem[1], x[1000:2000])
        np.testing.assert_array_equal(com[1], x[500:1500])  # passo de 2 s

    def test_exemplo_do_relatorio_2_4_6(self):
        x = np.array([2.0, 4.0, 6.0])
        z = A["normalizar_janela"](x, "Z-score por janela")
        np.testing.assert_allclose(z, [-1.2247449, 0.0, 1.2247449], atol=1e-6)
        mm = A["normalizar_janela"](x, "Min-Max por janela")
        np.testing.assert_allclose(mm, [0.0, 0.5, 1.0], atol=1e-9)

    def test_zscore_por_janela_media_zero_desvio_um(self):
        x = np.random.default_rng(0).normal(5, 3, 1000)
        z = A["normalizar_janela"](x, "Z-score por janela")
        self.assertAlmostEqual(z.mean(), 0.0, places=9)
        self.assertAlmostEqual(z.std(), 1.0, places=6)

    def test_modos_que_nao_se_aplicam_nao_alteram_o_sinal(self):
        x = np.array([1.0, 2.0, 3.0])
        np.testing.assert_array_equal(A["normalizar_janela"](x, "Nenhuma"), x)
        np.testing.assert_array_equal(
            A["normalizar_janela"](x, "Z-score por registo (doente)"), x)
        np.testing.assert_array_equal(A["normalizar_registo"](x, "Nenhuma"), x)
        np.testing.assert_array_equal(A["normalizar_registo"](x, "Min-Max por janela"), x)


class TesteDeteccaoDePicos(unittest.TestCase):
    def test_comparar_picos_exemplo_conhecido(self):
        r = A["comparar_picos"]([1, 2, 3, 4], [1.01, 2.5, 3.02, 4.01, 5.0], 0.05)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (3, 2, 1))
        np.testing.assert_allclose(r["erros"], [0.01, 0.02, 0.01], atol=1e-9)
        self.assertEqual(list(r["ver_ok"]), [True, False, True, True])

    def test_cada_deteccao_so_e_usada_uma_vez(self):
        r = A["comparar_picos"]([1.00, 1.04], [1.02], 0.05)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (1, 0, 1))

    def test_sem_deteccoes_todos_sao_falsos_negativos(self):
        r = A["comparar_picos"]([1, 2, 3], [], 0.05)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (0, 0, 3))

    def test_indicadores(self):
        s, v, f = A["indicadores_picos"](8, 2, 2)
        self.assertAlmostEqual(s, 0.8)
        self.assertAlmostEqual(v, 0.8)
        self.assertAlmostEqual(f, 0.8)
        self.assertTrue(np.isnan(A["indicadores_picos"](0, 0, 0)[0]))

    def test_ambos_os_algoritmos_encontram_picos_regulares(self):
        t, x = trem_de_picos(0.5 + np.arange(8), 8.0)
        for metodo in A["METODOS_PICOS"]:
            idx = A["detectar_picos"](x, FS, metodo)
            np.testing.assert_allclose(idx / FS, 0.5 + np.arange(8), atol=0.01,
                                       err_msg=metodo)

    def test_detecao_nao_depende_da_escala(self):
        rng = np.random.default_rng(2)
        _, b, _ = A["gerar_registo"](0, rng, FS, 20, 0.035, 0.08, 0.025, 2, 0.5, 1.0)
        f = A["filtrar_ecg"](b, FS, 0.5, 40, 4, True)[:1000]
        z = (f - f.mean()) / f.std()
        for metodo in A["METODOS_PICOS"]:
            np.testing.assert_array_equal(A["detectar_picos"](f, FS, metodo),
                                          A["detectar_picos"](z, FS, metodo))

    def test_registo_limpo_e_detectado_quase_na_perfeicao(self):
        for rot in (0, 1):
            for metodo in A["METODOS_PICOS"]:
                vp = fp = fn = 0
                for sem in range(3):
                    _, b, bats = A["gerar_registo"](rot, np.random.default_rng(sem), FS, 30,
                                                    0.0, 0.0, 0.0, 0, 0.0, 1.0)
                    f = A["filtrar_ecg"](b, FS, 0.5, 40, 4, True)
                    d = A["deteccao_registo"](f, bats, FS, 4.0, metodo, 0.05)
                    vp, fp, fn = vp + d["tp"], fp + d["fp"], fn + d["fn"]
                sens, vpp, _ = A["indicadores_picos"](vp, fp, fn)
                self.assertGreaterEqual(sens, 0.99, (rot, metodo))
                self.assertGreaterEqual(vpp, 0.99, (rot, metodo))

    def test_mais_ruido_piora_o_detector_por_prominencia(self):
        def vpp(ruido):
            fp = vp = 0
            for sem in range(4):
                _, b, bats = A["gerar_registo"](0, np.random.default_rng(sem), FS, 30,
                                                ruido, 0.08, 0.025, 2, 0.5, 1.0)
                f = A["filtrar_ecg"](b, FS, 0.5, 40, 4, True)
                d = A["deteccao_registo"](f, bats, FS, 4.0, A["METODO_PROM"], 0.05)
                vp, fp = vp + d["tp"], fp + d["fp"]
            return vp / (vp + fp)
        self.assertLess(vpp(0.3), vpp(0.0) - 0.05)

    def test_erro_temporal_pequeno_em_registo_limpo(self):
        _, b, bats = A["gerar_registo"](0, np.random.default_rng(0), FS, 30,
                                        0.0, 0.0, 0.0, 0, 0.0, 1.0)
        f = A["filtrar_ecg"](b, FS, 0.5, 40, 4, True)
        d = A["deteccao_registo"](f, bats, FS, 4.0, A["METODO_PROM"], 0.05)
        self.assertLess(np.max(np.abs(d["erros"])), 0.012)  # ≈ 3 amostras a 250 Hz


class TesteCaracteristicas(unittest.TestCase):
    def test_ritmo_regular_60_bpm(self):
        _, x = trem_de_picos(0.5 + np.arange(8), 8.0)
        for metodo in A["METODOS_PICOS"]:
            f = A["extrair_caracteristicas"](x, FS, A["GRUPOS_FEAT"], metodo)
            self.assertEqual(f["Nº de picos R"], 8.0)
            self.assertAlmostEqual(f["FC estimada (bpm)"], 60.0, delta=0.5)
            self.assertLess(f["SDRR (s)"], 0.005)
            self.assertLess(f["RMSSD (s)"], 0.005)

    def test_variabilidade_com_valores_calculados_a_mao(self):
        # RR = 0,8; 1,0; 0,7; 1,1 s  →  FC = 60/0,9; SDRR = 0,1581; RMSSD = 0,3109
        _, x = trem_de_picos([0.5, 1.3, 2.3, 3.0, 4.1], 5.5)
        for metodo in A["METODOS_PICOS"]:
            f = A["extrair_caracteristicas"](x, FS, ["Ritmo (picos R)"], metodo)
            self.assertEqual(f["Nº de picos R"], 5.0)
            self.assertAlmostEqual(f["FC estimada (bpm)"], 60 / 0.9, delta=0.05)
            self.assertAlmostEqual(f["SDRR (s)"], 0.15811, delta=1e-3)
            self.assertAlmostEqual(f["RMSSD (s)"], 0.31091, delta=1e-3)

    def test_estatisticas_temporais(self):
        x = np.array([1.0, -1.0, 1.0, -1.0] * 100)
        f = A["extrair_caracteristicas"](x, FS, ["Estatísticas temporais"])
        self.assertAlmostEqual(f["Média"], 0.0)
        self.assertAlmostEqual(f["RMS"], 1.0)
        self.assertAlmostEqual(f["Energia média"], 1.0)
        self.assertAlmostEqual(f["Amplitude pico a pico"], 2.0)

    def test_caracteristicas_espectrais_de_um_seno_de_10hz(self):
        t = np.arange(4 * FS) / FS
        f = A["extrair_caracteristicas"](np.sin(2 * np.pi * 10 * t), FS, ["Espectrais"])
        self.assertAlmostEqual(f["Frequência dominante (Hz)"], 10.0, delta=1.0)
        self.assertGreater(f["Potência rel. 5–15 Hz"], 0.9)
        total = (f["Potência rel. 0,5–5 Hz"] + f["Potência rel. 5–15 Hz"]
                 + f["Potência rel. 15–40 Hz"])
        self.assertLessEqual(total, 1.0 + 1e-9)

    def test_sem_picos_nao_gera_nan(self):
        f = A["extrair_caracteristicas"](np.zeros(1000), FS, ["Ritmo (picos R)"])
        self.assertTrue(all(np.isfinite(v) for v in f.values()))


class TesteDivisaoPorDoente(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, cls.exemplos, cls.todos = A["criar_dataset"](**parametros_dataset())

    def test_estrutura_do_dataset(self):
        df = self.df
        self.assertEqual(df["pessoa"].nunique(), 40)
        self.assertEqual(len(df), 40 * 5)        # (20 s × 250 − 1000) // 1000 + 1 = 5
        colunas = [c for c in df.columns if c not in ("classe", "pessoa", "janela")]
        self.assertEqual(len(colunas), 14)   # 5 estatísticas + 4 de ritmo + 5 espectrais
        self.assertTrue(np.isfinite(df[colunas].to_numpy()).all())
        self.assertEqual(len(self.todos), 40)

    def _conjuntos(self, df, **kw):
        tr, va, te = A["dividir_por_doente"](df, 0.2, 0.2, 7)
        pes = df["pessoa"].to_numpy()
        return (tr, va, te), [set(pes[i]) for i in (tr, va, te)]

    def test_nenhum_doente_em_dois_conjuntos(self):
        (tr, va, te), (p_tr, p_va, p_te) = self._conjuntos(self.df)
        self.assertFalse(p_tr & p_va or p_tr & p_te or p_va & p_te)
        self.assertEqual(len(p_tr) + len(p_va) + len(p_te), 40)
        self.assertEqual((len(p_tr), len(p_va), len(p_te)), (24, 8, 8))
        self.assertEqual(len(set(tr) | set(va) | set(te)), len(self.df))
        self.assertFalse(set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))

    def test_divisao_estratificada_por_classe(self):
        (tr, va, te), _ = self._conjuntos(self.df)
        for idx, esperado in ((te, 4), (va, 4), (tr, 12)):
            sub = self.df.iloc[idx]
            self.assertEqual(sub.loc[sub.classe == 1, "pessoa"].nunique(), esperado)
            self.assertEqual(sub.loc[sub.classe == 0, "pessoa"].nunique(), esperado)

    def test_com_sobreposicao_continua_sem_fuga(self):
        df, _, _ = A["criar_dataset"](**parametros_dataset(sobreposicao=0.5, n_pessoas=40))
        self.assertEqual(len(df), 40 * 9)        # (5000 − 1000) / 500 + 1 = 9
        _, (p_tr, p_va, p_te) = self._conjuntos(df)
        self.assertFalse(p_tr & p_va or p_tr & p_te or p_va & p_te)

    def test_mesma_semente_mesma_divisao(self):
        a = A["dividir_por_doente"](self.df, 0.2, 0.2, 7)
        b = A["dividir_por_doente"](self.df, 0.2, 0.2, 7)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)


class TesteMetricas(unittest.TestCase):
    def setUp(self):
        self.y = np.array([0, 0, 1, 1, 1, 0])
        self.p = np.array([0.1, 0.6, 0.9, 0.4, 0.8, 0.2])

    def test_matriz_de_confusao_e_metricas(self):
        m, (tn, fp, fn, tp) = A["calcular_metricas"](self.y, self.p, 0.5)
        self.assertEqual((tn, fp, fn, tp), (2, 1, 1, 2))
        for k in ("Sensibilidade", "Especificidade", "Precisão (VPP)", "F1-score",
                  "Acurácia", "Acurácia balanceada"):
            self.assertAlmostEqual(m[k], 2 / 3, places=9, msg=k)
        self.assertAlmostEqual(m["AUC-ROC"], 8 / 9, places=9)

    def test_limiar_alto_sem_previsoes_positivas(self):
        m, (tn, fp, fn, tp) = A["calcular_metricas"](self.y, self.p, 0.99)
        self.assertEqual((fp, tp), (0, 0))
        self.assertEqual(m["Sensibilidade"], 0.0)
        self.assertTrue(np.isnan(m["Precisão (VPP)"]))

    def test_classe_unica_nao_tem_auc(self):
        m, _ = A["calcular_metricas"](np.array([1, 1, 1]), np.array([0.2, 0.6, 0.9]), 0.5)
        self.assertTrue(np.isnan(m["AUC-ROC"]))

    def test_limiar_para_sensibilidade_alvo(self):
        y = np.array([1] * 5 + [0] * 5)
        p = np.array([0.2, 0.4, 0.6, 0.8, 1.0, 0.1, 0.15, 0.3, 0.35, 0.5])
        lim = A["limiar_para_sensibilidade"](y, p, 0.8)
        self.assertGreaterEqual(np.mean(p[y == 1] >= lim), 0.8)

    def test_bootstrap_por_doente(self):
        rng = np.random.default_rng(0)
        pessoas = np.repeat([f"P{i}" for i in range(12)], 5)
        y = np.repeat([0, 1] * 6, 5)
        p = np.clip(0.5 + 0.35 * (2 * y - 1) + rng.normal(0, 0.25, len(y)), 0, 1)
        ic = A["ic_bootstrap"](y, p, pessoas, 0.5, 200, 1)
        self.assertEqual(set(ic), {"Sensibilidade", "Especificidade", "AUC-ROC",
                                   "Acurácia balanceada"})
        for lo, hi in ic.values():
            self.assertTrue(0.0 <= lo <= hi <= 1.0)
        self.assertEqual(ic, A["ic_bootstrap"](y, p, pessoas, 0.5, 200, 1))


class TesteReprodutibilidade(unittest.TestCase):
    def test_mesma_semente_mesmo_dataset(self):
        d1, _, _ = A["criar_dataset"](**parametros_dataset(n_pessoas=40))
        d2, _, _ = A["criar_dataset"](**parametros_dataset(n_pessoas=40))
        pd.testing.assert_frame_equal(d1, d2)

    def test_semente_diferente_dataset_diferente(self):
        d1, _, _ = A["criar_dataset"](**parametros_dataset(semente=1))
        d2, _, _ = A["criar_dataset"](**parametros_dataset(semente=2))
        self.assertFalse(d1.drop(columns="pessoa").equals(d2.drop(columns="pessoa")))

    def test_impressao_digital(self):
        a = np.array([0.1234, 0.5678, -0.0])
        self.assertEqual(A["impressao"](a), A["impressao"](a.copy()))
        self.assertEqual(A["impressao"](a), A["impressao"](a + 1e-9))   # abaixo do arredondamento
        self.assertNotEqual(A["impressao"](a), A["impressao"](a + 1e-3))

    def test_versoes_registadas(self):
        v = A["versoes"]()
        for k in ("Python", "numpy", "pandas", "scipy", "scikit-learn", "matplotlib"):
            self.assertIn(k, v)
            self.assertTrue(v[k])


if __name__ == "__main__":
    unittest.main(verbosity=2)
