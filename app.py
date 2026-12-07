"""
T11 — Análise de séries temporais biomédicas (ECG sintético)
Unidade IV — Algoritmos de Diagnóstico e Apoio à Decisão

AVISO: dados e rótulos artificiais. Este projecto não é um dispositivo médico
e não deve ser utilizado para diagnóstico ou decisões clínicas.
"""

import hashlib
import json
import platform

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from scipy.signal import (
    butter, sosfiltfilt, sosfreqz, iirnotch, filtfilt,
    find_peaks, welch, spectrogram,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve, classification_report,
    ConfusionMatrixDisplay,
)

# ---------------------------------------------------------------------
# CONFIGURAÇÃO DA PÁGINA
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="T11 | Séries temporais biomédicas",
    page_icon="❤️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem;}
    .stTabs [data-baseweb="tab"] {padding: 6px 12px;}
    div[data-testid="stMetric"] {
        background: rgba(128,128,128,.08);
        border: 1px solid rgba(128,128,128,.22);
        padding: 10px 14px; border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

NOMES_CLASSES = ["Padrão A", "Padrão B"]
NORMALIZACOES = [
    "Nenhuma", "Z-score por janela", "Min-Max por janela",
    "Z-score por registo (doente)",
]
GRUPOS_FEAT = ["Estatísticas temporais", "Ritmo (picos R)", "Espectrais"]

METODO_PROM = "Prominência (scipy find_peaks)"
METODO_PT = "Pan–Tompkins simplificado"
METODOS_PICOS = [METODO_PROM, METODO_PT]
LIMIAR_PT = 0.20  # fracção do máximo do sinal integrado (Pan–Tompkins simplificado)
DESCRICAO_PICOS = {
    METODO_PROM: ("Máximos locais com proeminência ≥ 35 % da amplitude pico a pico da janela "
                  "e distância mínima de 250 ms (scipy.signal.find_peaks)."),
    METODO_PT: ("Passa-banda 5–15 Hz → derivada → quadrado → integração em janela móvel de 150 ms "
                f"→ limiar fixo de {int(LIMIAR_PT * 100)} % do máximo → refinamento do pico R no sinal. "
                "Versão simplificada (offline, sem limiares adaptativos) do algoritmo de "
                "Pan e Tompkins (1985)."),
}

# Valores por omissão de TODOS os parâmetros (cada um vive na sua aba)
DEFAULTS = dict(
    n_pessoas=60, prevalencia=0.5, variab_ganho=0.30, semente=20261026,
    pessoa_exemplo=1,
    fs=250, duracao=30,
    ruido=0.035, deriva=0.08, rede=0.025, n_art=2, amp_art=0.5,
    low=0.5, high=40, ordem=4, notch=True,
    janela_s=4.0, sobreposicao=0.0, normalizacao="Z-score por registo (doente)",
    nperseg=128,
    grupos_feat=list(GRUPOS_FEAT),
    prop_teste=0.20, prop_val=0.20, mostrar_fuga=False,
    n_estimators=150, max_depth=0, class_weight="balanced",
    limiar=0.50, usar_limiar_val=False, sens_alvo=0.90, custo_fn=5,
    n_boot=300,
    metodo_picos=METODO_PROM, tol_ms=50,
)


def P(chave):
    """Lê o valor actual de um parâmetro (ou o valor por omissão)."""
    return st.session_state.get(chave, DEFAULTS[chave])


def repor_parametros():
    for k in DEFAULTS:
        st.session_state.pop(k, None)


def fmt(v, casas=3):
    return "N/D" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{casas}f}"


# ---------------------------------------------------------------------
# GERAÇÃO DO SINAL (amostragem, ruído e artefactos)
# ---------------------------------------------------------------------
def gerar_registo(rotulo, rng, fs, duracao, ruido, deriva, rede,
                  n_art, amp_art, ganho):
    """ECG artificial de um doente: ritmo, ruído, deriva, 50 Hz e artefactos.

    Devolve também os instantes reais dos batimentos (referência para validar a
    detecção dos picos R). Isto não consome números aleatórios: os dados gerados
    com uma dada semente são exactamente os mesmos da versão anterior.
    """
    t = np.arange(int(fs * duracao)) / fs
    hr = rng.uniform(58, 92) if rotulo == 0 else rng.uniform(85, 135)
    intervalo = 60.0 / hr

    batimentos = []
    instante = rng.uniform(0.2, 0.5)
    while instante < duracao - 0.25:
        batimentos.append(instante)
        if rotulo == 0:
            instante += intervalo + rng.normal(0, 0.025)
        else:
            instante += intervalo * rng.uniform(0.70, 1.35) + rng.normal(0, 0.035)

    ecg = np.zeros_like(t)
    for b in batimentos:
        ecg += 0.12 * np.exp(-0.5 * ((t - (b - 0.18)) / 0.035) ** 2)      # onda P
        ecg += -0.15 * np.exp(-0.5 * ((t - (b - 0.025)) / 0.010) ** 2)    # Q
        amplitude = 1.0 if rotulo == 0 else rng.uniform(0.65, 1.35)
        ecg += amplitude * np.exp(-0.5 * ((t - b) / 0.014) ** 2)          # R
        ecg += -0.25 * np.exp(-0.5 * ((t - (b + 0.025)) / 0.012) ** 2)   # S
        ecg += 0.28 * np.exp(-0.5 * ((t - (b + 0.25)) / 0.060) ** 2)      # T

    sinal = ganho * ecg
    sinal += deriva * np.sin(2 * np.pi * 0.25 * t + rng.uniform(0, 2 * np.pi))
    if rede > 0 and fs > 100:
        sinal += rede * np.sin(2 * np.pi * 50 * t + rng.uniform(0, 2 * np.pi))
    nivel = ruido if rotulo == 0 else ruido * 1.5
    sinal += rng.normal(0, nivel, size=len(t))

    for _ in range(int(n_art)):  # artefactos de movimento
        n = int(rng.uniform(0.3, 0.8) * fs)
        i = int(rng.integers(0, len(t) - n))
        tau = np.arange(n) / fs
        f_art = rng.uniform(1, 5)
        sinal[i:i + n] += (amp_art * np.hanning(n)
                           * np.sin(2 * np.pi * f_art * tau + rng.uniform(0, 2 * np.pi)))
    return t, sinal, np.asarray(batimentos, dtype=float)


# ---------------------------------------------------------------------
# PRÉ-PROCESSAMENTO
# ---------------------------------------------------------------------
def filtrar_ecg(sinal, fs, low, high, ordem, notch):
    nyq = fs / 2
    high = min(high, 0.95 * nyq)
    sos = butter(ordem, [low, high], btype="bandpass", fs=fs, output="sos")
    y = sosfiltfilt(sos, sinal)
    if notch and 50 < 0.98 * nyq:
        b, a = iirnotch(50, 30, fs=fs)
        y = filtfilt(b, a, y)
    return y


def normalizar_registo(x, modo):
    if modo == "Z-score por registo (doente)":
        return (x - x.mean()) / (x.std() + 1e-12)
    return x


def normalizar_janela(x, modo):
    if modo == "Z-score por janela":
        return (x - x.mean()) / (x.std() + 1e-12)
    if modo == "Min-Max por janela":
        return (x - x.min()) / (np.ptp(x) + 1e-12)
    return x


def segmentar(x, fs, janela_s, sobreposicao):
    n = int(round(janela_s * fs))
    passo = max(1, int(round(n * (1 - sobreposicao))))
    return [x[i:i + n] for i in range(0, len(x) - n + 1, passo)]


# ---------------------------------------------------------------------
# DETECÇÃO DOS PICOS R
# ---------------------------------------------------------------------
def _pan_tompkins(x, fs):
    """Pan–Tompkins simplificado: 5–15 Hz, derivada, quadrado, integração, limiar."""
    sos = butter(2, [5, 15], btype="bandpass", fs=fs, output="sos")
    y = sosfiltfilt(sos, x)
    d = np.gradient(y) * fs
    n_mov = max(1, int(round(0.150 * fs)))
    integ = np.convolve(d ** 2, np.ones(n_mov) / n_mov, mode="same")
    cand, _ = find_peaks(integ, height=LIMIAR_PT * np.max(integ),
                         distance=max(1, int(0.25 * fs)))
    r = max(1, int(round(0.10 * fs)))
    picos = {max(0, int(c) - r) + int(np.argmax(x[max(0, int(c) - r):int(c) + r + 1]))
             for c in cand}
    return np.array(sorted(picos), dtype=int)


def detectar_picos(x, fs, metodo=METODO_PROM):
    """Índices dos picos R de um segmento. Invariante a Z-score e Min-Max."""
    if metodo == METODO_PT:
        return _pan_tompkins(x, fs)
    picos, _ = find_peaks(x, prominence=0.35 * np.ptp(x),
                          distance=max(1, int(0.25 * fs)))
    return picos


# ---------------------------------------------------------------------
# CARACTERÍSTICAS
# ---------------------------------------------------------------------
def extrair_caracteristicas(x, fs, grupos, metodo_picos=METODO_PROM):
    f = {}
    if "Estatísticas temporais" in grupos:
        f["Média"] = float(np.mean(x))
        f["Desvio padrão"] = float(np.std(x))
        f["Amplitude pico a pico"] = float(np.ptp(x))
        f["RMS"] = float(np.sqrt(np.mean(x ** 2)))
        f["Energia média"] = float(np.mean(x ** 2))
    if "Ritmo (picos R)" in grupos:
        picos = detectar_picos(x, fs, metodo_picos)
        rr = np.diff(picos) / fs
        f["Nº de picos R"] = float(len(picos))
        f["FC estimada (bpm)"] = float(60 / np.mean(rr)) if len(rr) > 0 else 0.0
        f["SDRR (s)"] = float(np.std(rr)) if len(rr) > 1 else 0.0
        f["RMSSD (s)"] = float(np.sqrt(np.mean(np.diff(rr) ** 2))) if len(rr) > 2 else 0.0
    if "Espectrais" in grupos:
        freqs, psd = welch(x, fs=fs, nperseg=min(len(x), 256))
        total = np.sum(psd) + 1e-12

        def banda(a, b):
            m = (freqs >= a) & (freqs < b)
            return float(np.sum(psd[m]) / total)

        p = psd / total
        f["Potência rel. 0,5–5 Hz"] = banda(0.5, 5)
        f["Potência rel. 5–15 Hz"] = banda(5, 15)
        f["Potência rel. 15–40 Hz"] = banda(15, 40)
        f["Frequência dominante (Hz)"] = float(freqs[np.argmax(psd)])
        f["Entropia espectral"] = float(-np.sum(p * np.log2(p + 1e-12)) / np.log2(len(p)))
    return f


@st.cache_data(show_spinner="A gerar e processar os sinais...")
def criar_dataset(n_pessoas, prevalencia, duracao, fs, semente, ruido, deriva,
                  rede, n_art, amp_art, variab_ganho, low, high, ordem, notch,
                  janela_s, sobreposicao, normalizacao, grupos,
                  metodo_picos=METODO_PROM):
    rng = np.random.default_rng(semente)
    n_b = int(np.clip(round(n_pessoas * prevalencia), 4, n_pessoas - 4))
    rotulos = np.array([1] * n_b + [0] * (n_pessoas - n_b))
    rng.shuffle(rotulos)

    registos, exemplos, todos = [], {}, {}
    contagem = {0: 0, 1: 0}

    for i, rotulo in enumerate(rotulos):
        pid = f"P{i + 1:03d}"
        ganho = float(rng.lognormal(0, variab_ganho))
        t, bruto, bats = gerar_registo(int(rotulo), rng, fs, duracao, ruido, deriva,
                                       rede, n_art, amp_art, ganho)
        filtrado = filtrar_ecg(bruto, fs, low, high, ordem, notch)
        registo_norm = normalizar_registo(filtrado, normalizacao)
        todos[pid] = dict(filtrado=filtrado, bats=bats, classe=int(rotulo))

        if contagem[int(rotulo)] < 4:  # guarda 4 exemplos de cada classe
            exemplos[pid] = dict(t=t, bruto=bruto, filtrado=filtrado, bats=bats,
                                 classe=int(rotulo), ganho=ganho)
            contagem[int(rotulo)] += 1

        for j, janela in enumerate(segmentar(registo_norm, fs, janela_s, sobreposicao)):
            x = normalizar_janela(janela, normalizacao)
            linha = extrair_caracteristicas(x, fs, grupos, metodo_picos)
            linha.update(classe=int(rotulo), pessoa=pid, janela=j + 1)
            registos.append(linha)

    return pd.DataFrame(registos), dict(sorted(exemplos.items())), todos


# ---------------------------------------------------------------------
# DIVISÃO POR DOENTE, TREINO E MÉTRICAS
# ---------------------------------------------------------------------
def dividir_por_doente(df, prop_teste, prop_val, semente):
    """Divide DOENTES (não janelas) em treino/validação/teste, estratificado."""
    pessoas = df.groupby("pessoa")["classe"].first()
    ids, y = pessoas.index.to_numpy(), pessoas.to_numpy()
    ids_trv, ids_te, y_trv, _ = train_test_split(
        ids, y, test_size=prop_teste, stratify=y, random_state=semente)
    ids_tr, ids_va = train_test_split(
        ids_trv, test_size=prop_val / (1 - prop_teste),
        stratify=y_trv, random_state=semente)
    pes = df["pessoa"].to_numpy()
    return (np.where(np.isin(pes, ids_tr))[0],
            np.where(np.isin(pes, ids_va))[0],
            np.where(np.isin(pes, ids_te))[0])


def criar_modelo(n_estimators, max_depth, class_weight, semente):
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=None if max_depth == 0 else max_depth,
        class_weight="balanced" if class_weight == "balanced" else None,
        random_state=semente, n_jobs=-1,
    )


@st.cache_data(show_spinner="A treinar o modelo...")
def treinar(df, colunas, idx_tr, idx_va, idx_te,
            n_estimators, max_depth, class_weight, semente):
    X = df[list(colunas)].to_numpy()
    y = df["classe"].to_numpy()
    modelo = criar_modelo(n_estimators, max_depth, class_weight, semente)
    modelo.fit(X[idx_tr], y[idx_tr])

    def prever(idx):
        p = modelo.predict_proba(X[idx])[:, 1]
        arvores = np.array([a.predict_proba(X[idx])[:, 1] for a in modelo.estimators_])
        return p, arvores.std(axis=0)

    p_tr, _ = prever(idx_tr)
    p_va, s_va = prever(idx_va)
    p_te, s_te = prever(idx_te)
    return dict(modelo=modelo, p_tr=p_tr, p_va=p_va, s_va=s_va,
                p_te=p_te, s_te=s_te,
                importancia=modelo.feature_importances_)


@st.cache_data(show_spinner=False)
def comparar_divisao_errada(X, y, n_estimators, max_depth, class_weight,
                            prop_teste, semente):
    """Divisão ERRADA por janela, para mostrar o efeito da fuga de dados."""
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=prop_teste, stratify=y, random_state=semente)
    m = criar_modelo(n_estimators, max_depth, class_weight, semente)
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    return float(np.mean((p >= 0.5) == yte)), float(roc_auc_score(yte, p))


def calcular_metricas(y, p, limiar):
    pred = (p >= limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    div = lambda a, b: a / b if b else float("nan")
    sens, esp = div(tp, tp + fn), div(tn, tn + fp)
    prec = div(tp, tp + fp)
    f1 = div(2 * prec * sens, prec + sens) if not np.isnan(prec) and not np.isnan(sens) else float("nan")
    dois = len(np.unique(y)) == 2
    metricas = {
        "Acurácia": (tp + tn) / len(y),
        "Acurácia balanceada": float(np.nanmean([sens, esp])),
        "Sensibilidade": sens,
        "Especificidade": esp,
        "Precisão (VPP)": prec,
        "F1-score": f1,
        "AUC-ROC": float(roc_auc_score(y, p)) if dois else float("nan"),
        "AUC-PR": float(average_precision_score(y, p)) if dois else float("nan"),
    }
    return metricas, (int(tn), int(fp), int(fn), int(tp))


def limiar_para_sensibilidade(y, p, alvo):
    pos = p[y == 1]
    if len(pos) == 0:
        return 0.5
    return float(np.clip(np.quantile(pos, 1 - alvo), 0.01, 0.99))


@st.cache_data(show_spinner="A calcular intervalos de confiança...")
def ic_bootstrap(y, p, pessoas, limiar, n_boot, semente):
    """Bootstrap por DOENTE (reamostra pessoas, não janelas)."""
    rng = np.random.default_rng(semente)
    ids = np.unique(pessoas)
    grupos = {i: np.where(pessoas == i)[0] for i in ids}
    chaves = ["Sensibilidade", "Especificidade", "AUC-ROC", "Acurácia balanceada"]
    res = {k: [] for k in chaves}
    for _ in range(n_boot):
        amostra = rng.choice(ids, size=len(ids), replace=True)
        idx = np.concatenate([grupos[i] for i in amostra])
        if len(np.unique(y[idx])) < 2:
            continue
        m, _ = calcular_metricas(y[idx], p[idx], limiar)
        for k in chaves:
            res[k].append(m[k])
    out = {}
    for k, v in res.items():
        v = np.array(v, dtype=float)
        out[k] = ((float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
                  if len(v) > 10 and not np.all(np.isnan(v)) else (float("nan"), float("nan")))
    return out


# ---------------------------------------------------------------------
# VALIDAÇÃO DA DETECÇÃO DOS PICOS R (contra os instantes reais do gerador)
# ---------------------------------------------------------------------
def comparar_picos(verdadeiros, detectados, tol):
    """Emparelhamento 1 para 1 (o mais próximo dentro de 'tol' s).

    Ambos os vectores devem estar ordenados no tempo. Devolve VP, FP, FN, os
    erros temporais (detectado − real, em s) e as máscaras dos emparelhados.
    """
    ver = np.asarray(verdadeiros, dtype=float)
    det = np.asarray(detectados, dtype=float)
    det_ok = np.zeros(len(det), dtype=bool)
    ver_ok = np.zeros(len(ver), dtype=bool)
    erros = []
    for i, v in enumerate(ver):
        if len(det) == 0:
            break
        d = np.abs(det - v)
        d[det_ok] = np.inf
        k = int(np.argmin(d))
        if d[k] <= tol:
            det_ok[k], ver_ok[i] = True, True
            erros.append(det[k] - v)
    vp = int(ver_ok.sum())
    return dict(tp=vp, fp=len(det) - vp, fn=len(ver) - vp,
                erros=np.array(erros, dtype=float), det_ok=det_ok, ver_ok=ver_ok)


def deteccao_registo(x, bats, fs, janela_s, metodo, tol_s):
    """Detecta janela a janela (como na extracção de características) e compara.

    Só entram janelas completas, sem sobreposição. Batimentos e detecções a menos
    de 'tol_s' das extremidades da janela são ignorados: o detector não os pode
    confirmar e contá-los distorceria os erros.
    """
    n = int(round(janela_s * fs))
    det, ver, rr_d, rr_v, fc_erros = [], [], [], [], []
    for i in range(0, len(x) - n + 1, n):
        t0, t1 = i / fs + tol_s, (i + n) / fs - tol_s
        td = (i + detectar_picos(x[i:i + n], fs, metodo)) / fs
        td = td[(td >= t0) & (td < t1)]
        tv = bats[(bats >= t0) & (bats < t1)]
        det.append(td)
        ver.append(tv)
        if len(td) > 1:
            rr_d.append((td[1:], np.diff(td)))
        if len(tv) > 1:
            rr_v.append((tv[1:], np.diff(tv)))
        if len(td) > 1 and len(tv) > 1:
            fc_erros.append(abs(60 / np.mean(np.diff(td)) - 60 / np.mean(np.diff(tv))))
    cat = lambda L: np.concatenate(L) if L else np.array([])
    det, ver = cat(det), cat(ver)
    res = comparar_picos(ver, det, tol_s)
    res.update(det=det, ver=ver,
               rr_det_t=cat([a for a, _ in rr_d]), rr_det=cat([b for _, b in rr_d]),
               rr_ver_t=cat([a for a, _ in rr_v]), rr_ver=cat([b for _, b in rr_v]),
               erro_fc=float(np.mean(fc_erros)) if fc_erros else float("nan"))
    return res


def indicadores_picos(vp, fp, fn):
    div = lambda a, b: a / b if b else float("nan")
    sens, vpp = div(vp, vp + fn), div(vp, vp + fp)
    f1 = (div(2 * sens * vpp, sens + vpp)
          if not (np.isnan(sens) or np.isnan(vpp)) else float("nan"))
    return sens, vpp, f1


def avaliar_picos(todos, fs, janela_s, metodo, tol_s):
    """Tabela por doente (VP, FP, FN, erros) e vector de erros temporais (s)."""
    linhas, erros = [], []
    for pid, r in todos.items():
        d = deteccao_registo(r["filtrado"], r["bats"], fs, janela_s, metodo, tol_s)
        erros.append(d["erros"])
        linhas.append(dict(
            pessoa=pid, classe=r["classe"], batimentos=len(d["ver"]),
            VP=d["tp"], FP=d["fp"], FN=d["fn"],
            erro_abs_ms=(1000 * float(np.mean(np.abs(d["erros"])))
                         if len(d["erros"]) else float("nan")),
            erro_fc_bpm=d["erro_fc"]))
    return pd.DataFrame(linhas), (np.concatenate(erros) if erros else np.array([]))


@st.cache_data(show_spinner="A testar a robustez do detector...")
def robustez(variavel, valores, fs, duracao, janela_s, metodo, tol_s, semente,
             ruido, deriva, rede, n_art, amp_art, low, high, ordem, notch):
    """Sensibilidade e VPP do detector quando o ruído (ou os artefactos) aumenta.

    Usa sempre os mesmos 12 doentes sintéticos; só muda a variável testada.
    """
    saida = []
    for v in valores:
        rng = np.random.default_rng(semente)
        todos_r = {}
        for k in range(12):
            rot = k % 2
            _, bruto, bats = gerar_registo(
                rot, rng, fs, duracao, v if variavel == "ruido" else ruido,
                deriva, rede, n_art, v if variavel == "amp_art" else amp_art, 1.0)
            todos_r[k] = dict(filtrado=filtrar_ecg(bruto, fs, low, high, ordem, notch),
                              bats=bats, classe=rot)
        tab, _ = avaliar_picos(todos_r, fs, janela_s, metodo, tol_s)
        sens, vpp, _ = indicadores_picos(int(tab["VP"].sum()), int(tab["FP"].sum()),
                                         int(tab["FN"].sum()))
        saida.append((float(v), sens, vpp))
    return saida


# ---------------------------------------------------------------------
# REPRODUTIBILIDADE
# ---------------------------------------------------------------------
def versoes():
    import matplotlib
    import scipy
    import sklearn
    return {
        "Python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "streamlit": str(getattr(st, "__version__", "?")),
    }


def impressao(valores, casas=5):
    """Impressão digital (SHA-256 abreviado) de uma tabela/vector numérico.

    Duas execuções com a mesma impressão digital produziram os mesmos números.
    """
    a = np.round(np.asarray(valores, dtype=float), casas) + 0.0  # +0.0: -0.0 → 0.0
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:12]


# ---------------------------------------------------------------------
# CABEÇALHO
# ---------------------------------------------------------------------
c_tit, c_btn = st.columns([5, 1])
c_tit.title(" Análise de séries temporais biomédicas")
c_tit.caption("Unidade IV · Algoritmos de Diagnóstico e Apoio à Decisão · "
              "ECG sintético com pré-processamento e aprendizagem automática")
c_btn.write("")
c_btn.button("↩️ Repor parâmetros", on_click=repor_parametros)

st.warning(
    "Demonstração exclusivamente académica. Os sinais e os rótulos são artificiais; "
    "os resultados não têm validade clínica e não permitem diagnosticar doenças."
)

# ---------------------------------------------------------------------
# PIPELINE (lê os parâmetros definidos nas abas)
# ---------------------------------------------------------------------
grupos_sel = tuple(P("grupos_feat")) or (GRUPOS_FEAT[0],)
semente = int(P("semente"))

df, exemplos, todos = criar_dataset(
    int(P("n_pessoas")), float(P("prevalencia")), int(P("duracao")), int(P("fs")),
    semente, float(P("ruido")), float(P("deriva")), float(P("rede")),
    int(P("n_art")), float(P("amp_art")), float(P("variab_ganho")),
    float(P("low")), float(P("high")), int(P("ordem")), bool(P("notch")),
    float(P("janela_s")), float(P("sobreposicao")), P("normalizacao"), grupos_sel,
    str(P("metodo_picos")),
)
colunas = [c for c in df.columns if c not in ("classe", "pessoa", "janela")]
y_all = df["classe"].to_numpy()

try:
    idx_tr, idx_va, idx_te = dividir_por_doente(
        df, float(P("prop_teste")), float(P("prop_val")), semente)
except ValueError as erro:
    st.error(f"Não foi possível dividir os doentes por classe: {erro}. "
             "Aumente o número de pessoas ou a prevalência do Padrão B.")
    st.stop()

R = treinar(df, tuple(colunas), idx_tr, idx_va, idx_te,
            int(P("n_estimators")), int(P("max_depth")), P("class_weight"), semente)
y_tr, y_va, y_te = y_all[idx_tr], y_all[idx_va], y_all[idx_te]
fp_dados = impressao(df[colunas].to_numpy())
fp_prev = impressao(R["p_te"])
pes_te = df["pessoa"].to_numpy()[idx_te]

limiar = float(P("limiar"))
if P("usar_limiar_val"):
    limiar = limiar_para_sensibilidade(y_va, R["p_va"], float(P("sens_alvo")))

met_te, (tn, fp, fn, tp) = calcular_metricas(y_te, R["p_te"], limiar)
met_va, _ = calcular_metricas(y_va, R["p_va"], limiar)

ids_ex = list(exemplos.keys())
pid_ex = ids_ex[int(P("pessoa_exemplo")) - 1]
ex = exemplos[pid_ex]
fs = int(P("fs"))

# ---------------------------------------------------------------------
# ABAS
# ---------------------------------------------------------------------
(t_resumo, t_coorte, t_amostr, t_ruido, t_filtro, t_seg, t_tf, t_picos, t_feat,
 t_div, t_modelo, t_metr, t_inc, t_exp) = st.tabs([
    "📋 Resumo", "👥 Coorte e classes", "📡 Amostragem", "🔊 Ruído e artefactos",
    "🎛️ Filtragem", "✂️ Segmentação e normalização", "〰️ Tempo-frequência",
    "🎯 Picos R", "🧮 Características", "🔀 Divisão e fuga de dados", "🧠 Modelo",
    "📊 Métricas e erros clínicos", "🎲 Incerteza e limites", "⬇️ Exportar",
])

# ----------------------------- RESUMO --------------------------------
with t_resumo:
    st.subheader("Visão geral da simulação")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Doentes sintéticos", df["pessoa"].nunique())
    m2.metric("Janelas totais", len(df))
    m3.metric("Treino", len(idx_tr))
    m4.metric("Validação", len(idx_va))
    m5.metric("Teste", len(idx_te))

    st.markdown("#### Onde cada ponto do enunciado é tratado")
    st.markdown(
        """
| Requisito do enunciado | Aba |
|---|---|
| Amostragem | 📡 Amostragem |
| Ruído e artefactos | 🔊 Ruído e artefactos |
| Filtragem | 🎛️ Filtragem |
| Segmentação e normalização | ✂️ Segmentação e normalização |
| Representação temporal e tempo-frequência | 〰️ Tempo-frequência |
| Detecção dos picos R e sua validação | 🎯 Picos R |
| Características e aprendizagem automática | 🧮 Características · 🧠 Modelo |
| Separação por doente, fuga de dados, treino/validação/teste | 🔀 Divisão e fuga de dados |
| Métricas, desequilíbrio de classes | 👥 Coorte e classes · 📊 Métricas |
| Erros clinicamente relevantes | 📊 Métricas e erros clínicos |
| Limites e incerteza | 🎲 Incerteza e limites |
| Interpretação sem alegar uso clínico | Avisos em todas as abas |
        """
    )
    st.markdown("#### Métricas no conjunto de teste")
    cols = st.columns(len(met_te))
    for c, (k, v) in zip(cols, met_te.items()):
        c.metric(k, fmt(v))
    st.caption(f"Limiar de decisão actual: {limiar:.2f}. "
               "Cada parâmetro é alterado na aba correspondente.")
    st.caption(f"Acertos no teste: {tn + tp} de {len(y_te)} janelas "
               f"(VP={tp}, VN={tn}, FP={fp}, FN={fn}; classe positiva = Padrão B).")

    with st.expander("🔁 Reprodutibilidade desta execução"):
        st.markdown(
            "Para comparar duas execuções (por exemplo, o computador do grupo e o do "
            "docente), compare a semente, as versões e as impressões digitais. "
            "Se a impressão digital dos **dados** coincide mas a das **previsões** "
            "não, a diferença está no modelo (versão do scikit-learn); se já a dos "
            "dados difere, está na geração ou na filtragem (numpy/scipy)."
        )
        r1, r2, r3 = st.columns(3)
        r1.metric("Semente", semente)
        r2.metric("Impressão digital dos dados", fp_dados)
        r3.metric("Impressão digital das previsões", fp_prev)
        st.dataframe(pd.DataFrame({"Componente": list(versoes().keys()),
                                   "Versão": list(versoes().values())}),
                     hide_index=True)
        st.caption("Estes valores também são gravados no ficheiro JSON da aba Exportar.")

# ----------------------------- COORTE --------------------------------
with t_coorte:
    st.subheader("Coorte sintética e desequilíbrio de classes")
    a, b = st.columns(2)
    a.slider("Número de doentes sintéticos", 40, 200, DEFAULTS["n_pessoas"],
             step=10, key="n_pessoas")
    b.slider("Prevalência do Padrão B", 0.15, 0.50, DEFAULTS["prevalencia"],
             step=0.05, key="prevalencia",
             help="Fracção de doentes com Padrão B. Valores baixos criam desequilíbrio.")
    a.slider("Variação do ganho entre doentes", 0.0, 0.6, DEFAULTS["variab_ganho"],
             step=0.05, key="variab_ganho",
             help="Simula diferenças de amplitude entre doentes/eléctrodos.")
    b.number_input("Semente aleatória", 1, 50_000_000, DEFAULTS["semente"],
                   step=1, key="semente")
    st.slider("Doente de exemplo usado nas visualizações (1–8)", 1, 8,
              DEFAULTS["pessoa_exemplo"], key="pessoa_exemplo")
    st.caption(f"Exemplo seleccionado: **{pid_ex}** — {NOMES_CLASSES[ex['classe']]}.")

    dist = pd.DataFrame({
        "Doentes": df.groupby("classe")["pessoa"].nunique(),
        "Janelas": df.groupby("classe").size(),
    }).reindex([0, 1]).fillna(0)
    dist.index = NOMES_CLASSES
    st.bar_chart(dist)

    prev = float(np.mean(y_all == 1))
    if prev < 0.35:
        st.info(f"Desequilíbrio: apenas {prev:.0%} das janelas são Padrão B. "
                "A acurácia torna-se enganadora; veja a baseline e a acurácia "
                "balanceada na aba Métricas.")

# ----------------------------- AMOSTRAGEM ----------------------------
with t_amostr:
    st.subheader("Amostragem")
    a, b = st.columns(2)
    a.select_slider("Frequência de amostragem (Hz)", [125, 250, 360, 500],
                    DEFAULTS["fs"], key="fs")
    b.slider("Duração do registo por doente (s)", 20, 60, DEFAULTS["duracao"],
             step=5, key="duracao")
    m1, m2, m3 = st.columns(3)
    m1.metric("Amostras por registo", f"{len(ex['t'])}")
    m2.metric("Intervalo entre amostras", f"{1000 / fs:.1f} ms")
    m3.metric("Frequência de Nyquist", f"{fs / 2:.0f} Hz")

    fig, ax = plt.subplots(figsize=(12, 3.5))
    n = int(1.5 * fs)
    ax.plot(ex["t"][:n], ex["bruto"][:n], lw=0.8)
    if fs <= 250:
        ax.plot(ex["t"][:n], ex["bruto"][:n], ".", ms=3)
    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("Amplitude (u.a.)")
    ax.set_title("Primeiros 1,5 s do sinal bruto (cada ponto é uma amostra)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Uma frequência baixa reduz o detalhe do complexo QRS (muito estreito); "
               "uma frequência alta aumenta o custo computacional. O filtro só pode "
               "actuar até à frequência de Nyquist.")

# ----------------------------- RUÍDO ---------------------------------
with t_ruido:
    st.subheader("Ruído e artefactos")
    a, b = st.columns(2)
    a.slider("Ruído aleatório (desvio padrão)", 0.0, 0.20, DEFAULTS["ruido"],
             step=0.005, key="ruido", help="No Padrão B o ruído é 1,5× maior.")
    b.slider("Deriva da linha de base (amplitude)", 0.0, 0.40, DEFAULTS["deriva"],
             step=0.01, key="deriva", help="Simula a respiração (0,25 Hz).")
    a.slider("Interferência da rede 50 Hz (amplitude)", 0.0, 0.20, DEFAULTS["rede"],
             step=0.005, key="rede")
    b.slider("Artefactos de movimento por registo", 0, 6, DEFAULTS["n_art"], key="n_art")
    a.slider("Amplitude dos artefactos", 0.1, 1.5, DEFAULTS["amp_art"],
             step=0.1, key="amp_art")

    resid = ex["bruto"] - ex["filtrado"]
    snr = 10 * np.log10(np.var(ex["filtrado"]) / (np.var(resid) + 1e-12))
    b.metric("Relação sinal/ruído aproximada", f"{snr:.1f} dB")

    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(ex["t"], ex["bruto"], lw=0.7)
    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("Amplitude (u.a.)")
    ax.set_title(f"Sinal bruto de {pid_ex} (ruído, deriva, 50 Hz e artefactos)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ----------------------------- FILTRAGEM -----------------------------
with t_filtro:
    st.subheader("Filtragem")
    a, b = st.columns(2)
    a.slider("Corte inferior (Hz)", 0.1, 2.0, DEFAULTS["low"], step=0.1, key="low")
    b.slider("Corte superior (Hz)", 20, 100, DEFAULTS["high"], step=5, key="high")
    a.slider("Ordem do filtro Butterworth", 1, 8, DEFAULTS["ordem"], key="ordem")
    b.checkbox("Filtro notch a 50 Hz", DEFAULTS["notch"], key="notch")
    if float(P("high")) > 0.95 * fs / 2:
        st.warning("O corte superior excede a frequência de Nyquist; foi limitado "
                   f"a {0.95 * fs / 2:.0f} Hz.")

    esq, dir_ = st.columns(2)
    with esq:
        sos = butter(int(P("ordem")), [float(P("low")), min(float(P("high")), 0.95 * fs / 2)],
                     btype="bandpass", fs=fs, output="sos")
        w, h = sosfreqz(sos, worN=2048, fs=fs)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(w, 20 * np.log10(np.abs(h) + 1e-12))
        ax.set_ylim(-60, 5)
        ax.set_xlim(0, min(100, fs / 2))
        ax.set_xlabel("Frequência (Hz)")
        ax.set_ylabel("Ganho (dB)")
        ax.set_title("Resposta em frequência do passa-banda")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with dir_:
        n = int(4 * fs)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(ex["t"][:n], ex["bruto"][:n], lw=0.7, alpha=0.7, label="Bruto")
        ax.plot(ex["t"][:n], ex["filtrado"][:n], lw=1.0, label="Filtrado")
        ax.set_xlabel("Tempo (s)")
        ax.set_title("Antes e depois (primeiros 4 s)")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    st.caption("O filtro é aplicado ao registo completo antes de segmentar, "
               "o que evita efeitos de borda em cada janela.")

    st.markdown("#### O notch de 50 Hz traz benefício adicional?")
    f_lo, f_hi, f_ord = float(P("low")), float(P("high")), int(P("ordem"))
    so_pb = filtrar_ecg(ex["bruto"], fs, f_lo, f_hi, f_ord, False)
    com_nt = filtrar_ecg(ex["bruto"], fs, f_lo, f_hi, f_ord, True)

    def psd_nt(sig):
        return welch(sig, fs=fs, nperseg=min(len(sig), 1024))

    def pot_50(sig):
        f_, p_ = psd_nt(sig)
        m_ = (f_ >= 49) & (f_ <= 51)
        return float(np.sum(p_[m_]) * (f_[1] - f_[0]))

    rms_nt = lambda s: float(np.sqrt(np.mean(s ** 2)))
    n1, n2, n3, n4 = st.columns(4)
    n1.metric("Potência 49–51 Hz (bruto)", f"{pot_50(ex['bruto']):.2e}")
    n2.metric("Só passa-banda", f"{pot_50(so_pb):.2e}")
    n3.metric("Passa-banda + notch", f"{pot_50(com_nt):.2e}")
    n4.metric("Variação do RMS com o notch",
              f"{100 * (rms_nt(com_nt) - rms_nt(so_pb)) / rms_nt(so_pb):+.2f} %")
    fig, ax = plt.subplots(figsize=(12, 3.2))
    for sig, rot in [(ex["bruto"], "Bruto"), (so_pb, "Só passa-banda"),
                     (com_nt, "Passa-banda + notch")]:
        f_, p_ = psd_nt(sig)
        ax.semilogy(f_, p_, lw=1.0, label=rot)
    ax.set_xlim(30, min(60, fs / 2))
    ax.set_xlabel("Frequência (Hz)")
    ax.set_ylabel("Densidade espectral")
    ax.set_title("Espectro à volta de 50 Hz")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Com corte superior de 40 Hz o passa-banda já atenua muito os 50 Hz; "
               "aumente o corte superior (por exemplo, para 80 Hz) e compare com e "
               "sem notch. O notch só se justifica se reduzir a potência residual "
               "sem alterar de forma relevante o RMS (morfologia).")

# ----------------------------- SEGMENTAÇÃO ---------------------------
with t_seg:
    st.subheader("Segmentação e normalização")
    a, b, c = st.columns(3)
    a.select_slider("Duração da janela (s)", [2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0],
                    DEFAULTS["janela_s"], key="janela_s")
    b.select_slider("Sobreposição entre janelas", [0.0, 0.25, 0.5],
                    DEFAULTS["sobreposicao"], key="sobreposicao",
                    format_func=lambda v: f"{int(v * 100)}%")
    c.selectbox("Normalização", NORMALIZACOES,
                NORMALIZACOES.index(DEFAULTS["normalizacao"]), key="normalizacao")

    janelas_ex = segmentar(ex["filtrado"], fs, float(P("janela_s")), float(P("sobreposicao")))
    st.caption(f"Cada doente gera {len(janelas_ex)} janelas. "
               "Janelas sobrepostas do mesmo doente são muito parecidas, "
               "por isso a divisão treino/teste tem de ser por doente.")

    esq, dir_ = st.columns(2)
    with esq:
        n_j = int(round(float(P("janela_s")) * fs))
        passo = max(1, int(round(n_j * (1 - float(P("sobreposicao"))))))
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(ex["t"], ex["filtrado"], lw=0.7)
        for k, i in enumerate(range(0, len(ex["t"]) - n_j + 1, passo)):
            ax.axvspan(ex["t"][i], ex["t"][i] + n_j / fs,
                       alpha=0.12, color="C1" if k % 2 else "C2")
        ax.set_xlabel("Tempo (s)")
        ax.set_title("Janelas sobre o registo filtrado")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with dir_:
        reg = normalizar_registo(ex["filtrado"], P("normalizacao"))
        jan = normalizar_janela(reg[:n_j], P("normalizacao"))
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(np.arange(n_j) / fs, ex["filtrado"][:n_j], lw=0.8, label="Filtrado")
        ax.plot(np.arange(n_j) / fs, jan, lw=1.0, label=f"Normalizado ({P('normalizacao')})")
        ax.set_xlabel("Tempo na janela (s)")
        ax.set_title("Primeira janela antes e depois da normalização")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    st.caption("A normalização por janela torna a média e o desvio padrão constantes, "
               "pelo que essas características deixam de ser informativas.")

# ----------------------------- TEMPO-FREQUÊNCIA ----------------------
with t_tf:
    st.subheader("Representação tempo-frequência")
    st.select_slider("Janela do espectrograma (amostras)", [64, 128, 256, 512],
                     DEFAULTS["nperseg"], key="nperseg")
    nps = int(P("nperseg"))
    esq, dir_ = st.columns(2)
    with esq:
        fig, ax = plt.subplots(figsize=(6, 4))
        for pid, e in exemplos.items():
            f_, p_ = welch(e["filtrado"], fs=fs, nperseg=min(len(e["filtrado"]), 512))
            ax.semilogy(f_, p_, lw=0.8, alpha=0.8,
                        color="C0" if e["classe"] == 0 else "C3")
        ax.plot([], [], color="C0", label="Padrão A")
        ax.plot([], [], color="C3", label="Padrão B")
        ax.set_xlim(0, 50)
        ax.set_xlabel("Frequência (Hz)")
        ax.set_ylabel("Densidade espectral")
        ax.set_title("Espectro (Welch) dos doentes de exemplo")
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with dir_:
        f_, t_, S = spectrogram(ex["filtrado"], fs=fs, nperseg=nps, noverlap=nps * 3 // 4)
        fig, ax = plt.subplots(figsize=(6, 4))
        im = ax.pcolormesh(t_, f_, 10 * np.log10(S + 1e-12), shading="auto")
        ax.set_ylim(0, 50)
        ax.set_xlabel("Tempo (s)")
        ax.set_ylabel("Frequência (Hz)")
        ax.set_title(f"Espectrograma de {pid_ex}")
        fig.colorbar(im, ax=ax, label="dB")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    st.caption("Janelas maiores dão melhor resolução em frequência e pior resolução no tempo; "
               "janelas menores fazem o inverso.")

# ----------------------------- PICOS R -------------------------------
with t_picos:
    st.subheader("Detecção dos picos R e validação")
    a, b = st.columns(2)
    a.selectbox("Algoritmo de detecção", METODOS_PICOS,
                METODOS_PICOS.index(DEFAULTS["metodo_picos"]), key="metodo_picos")
    b.slider("Tolerância de emparelhamento (ms)", 20, 100, DEFAULTS["tol_ms"],
             step=10, key="tol_ms")
    metodo_p, tol_p = str(P("metodo_picos")), float(P("tol_ms")) / 1000
    janela_p = float(P("janela_s"))
    st.caption(DESCRICAO_PICOS[metodo_p])
    st.caption("Como os sinais são sintéticos, o gerador conhece os instantes exactos dos "
               "batimentos. Uma detecção é correcta (VP) se estiver a menos da tolerância "
               "de um batimento real; é falso positivo (FP) se não corresponder a nenhum; "
               "um batimento real sem detecção é falso negativo (FN).")

    tab_p, erros_p = avaliar_picos(todos, fs, janela_p, metodo_p, tol_p)
    p_vp, p_fp, p_fn = (int(tab_p[c].sum()) for c in ("VP", "FP", "FN"))
    sens_p, vpp_p, f1_p = indicadores_picos(p_vp, p_fp, p_fn)
    e_med = 1000 * float(np.mean(erros_p)) if len(erros_p) else float("nan")
    e_dp = 1000 * float(np.std(erros_p)) if len(erros_p) else float("nan")
    e_abs = 1000 * float(np.mean(np.abs(erros_p))) if len(erros_p) else float("nan")
    q1, q2, q3, q4, q5 = st.columns(5)
    q1.metric("Sensibilidade", fmt(sens_p))
    q2.metric("Valor preditivo positivo", fmt(vpp_p))
    q3.metric("F1-score", fmt(f1_p))
    q4.metric("Erro temporal (ms)", f"{fmt(e_med, 1)} ± {fmt(e_dp, 1)}")
    q5.metric("Erro absoluto médio (ms)", fmt(e_abs, 1))
    st.caption(f"{p_vp + p_fn} batimentos de referência em {len(tab_p)} doentes: "
               f"VP={p_vp}, FP={p_fp}, FN={p_fn}. Só se avaliam janelas completas "
               f"de {janela_p:g} s, sem contar {int(tol_p * 1000)} ms junto às extremidades.")

    por_classe = tab_p.groupby("classe").agg(
        Doentes=("pessoa", "count"), Batimentos=("batimentos", "sum"),
        VP=("VP", "sum"), FP=("FP", "sum"), FN=("FN", "sum"),
        Erro_abs_ms=("erro_abs_ms", "mean"), Erro_FC_bpm=("erro_fc_bpm", "mean"),
    ).reindex([0, 1])
    por_classe.insert(5, "Sensibilidade", por_classe["VP"] / (por_classe["VP"] + por_classe["FN"]))
    por_classe.insert(6, "VPP", por_classe["VP"] / (por_classe["VP"] + por_classe["FP"]))
    por_classe.index = NOMES_CLASSES
    st.markdown("**Resultados por classe** (Erro_FC_bpm: erro médio absoluto da FC por janela)")
    st.dataframe(por_classe.round(3))

    d_ex = deteccao_registo(ex["filtrado"], ex["bats"], fs, janela_p, metodo_p, tol_p)
    max_trecho = max(0, int(P("duracao")) - 8)
    if st.session_state.get("picos_trecho", 0) > max_trecho:  # duração do registo diminuiu
        st.session_state["picos_trecho"] = max_trecho
    st.slider("Início do trecho mostrado (s)", 0, max_trecho, 0, key="picos_trecho")
    ini = float(st.session_state.get("picos_trecho", 0))
    fim = ini + 8
    t_ex, sig = ex["t"], ex["filtrado"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.2),
                                   gridspec_kw=dict(height_ratios=[3, 2]))
    mm = (t_ex >= ini) & (t_ex < fim)
    ax1.plot(t_ex[mm], sig[mm], lw=0.8, color="0.3")
    ax1.plot([], [], ":", color="C2", label="Instante real (gerador)")
    for v in d_ex["ver"][(d_ex["ver"] >= ini) & (d_ex["ver"] < fim)]:
        ax1.axvline(v, color="C2", ls=":", lw=0.9)
    sel = (d_ex["det"] >= ini) & (d_ex["det"] < fim)
    ok = d_ex["det_ok"]
    ax1.plot(d_ex["det"][sel & ok], np.interp(d_ex["det"][sel & ok], t_ex, sig),
             "v", color="C2", label="Detecção correcta (VP)")
    ax1.plot(d_ex["det"][sel & ~ok], np.interp(d_ex["det"][sel & ~ok], t_ex, sig),
             "x", color="C3", ms=9, mew=2, label="Falso positivo (FP)")
    fn_t = d_ex["ver"][~d_ex["ver_ok"]]
    fn_t = fn_t[(fn_t >= ini) & (fn_t < fim)]
    ax1.plot(fn_t, np.interp(fn_t, t_ex, sig), "o", mfc="none", color="C1",
             ms=11, mew=2, label="Batimento falhado (FN)")
    ax1.set_xlim(ini, fim)
    y_min, y_max = float(sig[mm].min()), float(sig[mm].max())
    ax1.set_ylim(y_min - 0.05 * (y_max - y_min), y_max + 0.30 * (y_max - y_min))  # espaço para a legenda
    ax1.set_ylabel("Amplitude (u.a.)")
    ax1.set_title(f"Picos R em {pid_ex} ({NOMES_CLASSES[ex['classe']]}): "
                  f"VP={d_ex['tp']}, FP={d_ex['fp']}, FN={d_ex['fn']} no registo")
    ax1.legend(fontsize=8, ncol=4, loc="upper right")
    ax1.grid(alpha=0.25)
    ax2.plot(d_ex["rr_ver_t"], d_ex["rr_ver"], "-o", ms=3, color="0.6", label="RR real")
    ax2.plot(d_ex["rr_det_t"], d_ex["rr_det"], "o", ms=4, color="C0", label="RR detectado")
    ax2.set_xlabel("Tempo (s)")
    ax2.set_ylabel("Intervalo RR (s)")
    ax2.set_title("Intervalos RR (registo completo)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Um batimento falhado (FN) cria um intervalo RR com cerca do dobro do valor; "
               "um falso positivo parte um intervalo em dois mais curtos. Ambos alteram a "
               "FC, a SDRR e a RMSSD usadas pelo classificador.")

    with st.expander("Resultados por doente"):
        st.dataframe(tab_p.round(3), hide_index=True)

    with st.expander("⚠️ Robustez: o que acontece quando o sinal piora?"):
        st.radio("Variável a aumentar", ["ruido", "amp_art"], key="rob_var",
                 format_func=lambda v: {"ruido": "Ruído aleatório (desvio padrão)",
                                        "amp_art": "Amplitude dos artefactos de movimento"}[v])
        if st.checkbox("Executar o teste (12 doentes sintéticos, 6 níveis)", key="rob_run"):
            var_r = st.session_state.get("rob_var", "ruido")
            niveis = (tuple(np.linspace(0.0, 0.20, 6).round(3)) if var_r == "ruido"
                      else tuple(np.linspace(0.1, 1.5, 6).round(2)))
            res_r = robustez(var_r, niveis, fs, int(P("duracao")), janela_p, metodo_p,
                             tol_p, semente, float(P("ruido")), float(P("deriva")),
                             float(P("rede")), int(P("n_art")), float(P("amp_art")),
                             float(P("low")), float(P("high")), int(P("ordem")),
                             bool(P("notch")))
            fig, ax = plt.subplots(figsize=(7, 3.4))
            ax.plot([r[0] for r in res_r], [r[1] for r in res_r], "-o", label="Sensibilidade")
            ax.plot([r[0] for r in res_r], [r[2] for r in res_r], "-s", label="VPP")
            ax.set_ylim(0, 1.05)
            ax.set_xlabel("Ruído (desvio padrão)" if var_r == "ruido" else "Amplitude dos artefactos")
            ax.set_ylabel("Detecção dos picos R")
            ax.set_title("Desempenho do detector vs. degradação do sinal")
            ax.grid(alpha=0.25)
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Os restantes parâmetros são os actualmente definidos nas outras abas.")

# ----------------------------- CARACTERÍSTICAS -----------------------
with t_feat:
    st.subheader("Extracção de características")
    st.multiselect("Grupos de características", GRUPOS_FEAT,
                   DEFAULTS["grupos_feat"], key="grupos_feat")
    if not P("grupos_feat"):
        st.warning("Nenhum grupo seleccionado: foi usado o grupo 'Estatísticas temporais'.")
    st.caption(f"{len(colunas)} características por janela: " + ", ".join(colunas))
    st.caption(f"Picos R detectados com: {P('metodo_picos')} (escolha na aba 🎯 Picos R).")

    n_lin = int(np.ceil(len(colunas) / 3))
    fig, axes = plt.subplots(n_lin, 3, figsize=(12, 2.6 * n_lin), squeeze=False)
    for ax, col in zip(axes.ravel(), colunas):
        ax.boxplot([df.loc[df.classe == 0, col], df.loc[df.classe == 1, col]])
        ax.set_xticks([1, 2])
        ax.set_xticklabels(NOMES_CLASSES, fontsize=8)
        ax.set_title(col, fontsize=9)
    for ax in axes.ravel()[len(colunas):]:
        ax.axis("off")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("**Média por classe**")
    resumo = df.groupby("classe")[colunas].mean().T
    resumo.columns = NOMES_CLASSES
    st.dataframe(resumo)

# ----------------------------- DIVISÃO -------------------------------
with t_div:
    st.subheader("Divisão por doente e prevenção de fuga de dados")
    a, b = st.columns(2)
    a.slider("Proporção de doentes para teste", 0.15, 0.35, DEFAULTS["prop_teste"],
             step=0.05, key="prop_teste")
    b.slider("Proporção de doentes para validação", 0.10, 0.30, DEFAULTS["prop_val"],
             step=0.05, key="prop_val")

    pes_all = df["pessoa"].to_numpy()
    linhas = []
    for nome, idx in [("Treino", idx_tr), ("Validação", idx_va), ("Teste", idx_te)]:
        sub = df.iloc[idx]
        linhas.append({
            "Conjunto": nome,
            "Doentes": sub["pessoa"].nunique(),
            "Doentes Padrão B": sub.loc[sub.classe == 1, "pessoa"].nunique(),
            "Janelas": len(sub),
            "Janelas Padrão B": int((sub.classe == 1).sum()),
        })
    st.dataframe(pd.DataFrame(linhas), hide_index=True)

    conj = [set(pes_all[i]) for i in (idx_tr, idx_va, idx_te)]
    sem_fuga = not (conj[0] & conj[1] or conj[0] & conj[2] or conj[1] & conj[2])
    if sem_fuga:
        st.success("Verificação: nenhum doente aparece em mais do que um conjunto.")
    else:
        st.error("Fuga de dados: há doentes repetidos entre conjuntos.")
    st.caption("O treino ajusta o modelo, a validação serve para escolher o limiar "
               "de decisão e o teste só é usado para a avaliação final.")

    st.checkbox("Comparar com uma divisão ERRADA (por janela)", key="mostrar_fuga")
    if P("mostrar_fuga"):
        acc_e, auc_e = comparar_divisao_errada(
            df[colunas].to_numpy(), y_all, int(P("n_estimators")), int(P("max_depth")),
            P("class_weight"), float(P("prop_teste")), semente)
        x1, x2, x3, x4 = st.columns(4)
        x1.metric("Acurácia (por janela, errada)", fmt(acc_e))
        x2.metric("AUC (por janela, errada)", fmt(auc_e))
        x3.metric("Acurácia (por doente, correcta)", fmt(met_te["Acurácia"]))
        x4.metric("AUC (por doente, correcta)", fmt(met_te["AUC-ROC"]))
        st.caption("A divisão por janela costuma dar resultados mais optimistas, porque "
                   "janelas do mesmo doente aparecem no treino e no teste.")

# ----------------------------- MODELO --------------------------------
with t_modelo:
    st.subheader("Modelo de aprendizagem automática (Random Forest)")
    a, b, c = st.columns(3)
    a.slider("Número de árvores", 50, 500, DEFAULTS["n_estimators"], step=50, key="n_estimators")
    b.slider("Profundidade máxima (0 = sem limite)", 0, 20, DEFAULTS["max_depth"], key="max_depth")
    c.selectbox("Pesos das classes", ["balanced", "nenhum"],
                ["balanced", "nenhum"].index(DEFAULTS["class_weight"]), key="class_weight",
                help="'balanced' compensa o desequilíbrio de classes.")

    m1, m2, m3 = st.columns(3)
    auc_tr = roc_auc_score(y_tr, R["p_tr"]) if len(np.unique(y_tr)) == 2 else float("nan")
    m1.metric("AUC no treino", fmt(auc_tr))
    m2.metric("AUC na validação", fmt(met_va["AUC-ROC"]))
    m3.metric("AUC no teste", fmt(met_te["AUC-ROC"]))
    st.caption("Uma grande diferença entre treino e validação indica sobreajuste.")

    imp = pd.Series(R["importancia"], index=colunas).sort_values()
    st.markdown("**Importância das características**")
    st.bar_chart(imp)

# ----------------------------- MÉTRICAS ------------------------------
with t_metr:
    st.subheader("Métricas e erros clinicamente relevantes")
    a, b = st.columns(2)
    a.checkbox("Escolher o limiar na validação (sensibilidade alvo)",
               DEFAULTS["usar_limiar_val"], key="usar_limiar_val")
    a.slider("Sensibilidade alvo", 0.50, 0.99, DEFAULTS["sens_alvo"], step=0.01,
             key="sens_alvo", disabled=not P("usar_limiar_val"))
    b.slider("Limiar de decisão (probabilidade de Padrão B)", 0.05, 0.95,
             DEFAULTS["limiar"], step=0.05, key="limiar",
             disabled=bool(P("usar_limiar_val")))
    b.slider("Custo de um falso negativo (relativo a um falso positivo = 1)",
             1, 20, DEFAULTS["custo_fn"], key="custo_fn")
    st.caption(f"Limiar em uso: **{limiar:.2f}**")

    tab_m = pd.DataFrame({"Validação": met_va, "Teste": met_te})
    cols = st.columns(4)
    for i, (k, v) in enumerate(met_te.items()):
        cols[i % 4].metric(k, fmt(v))
    with st.expander("Comparar validação e teste"):
        st.dataframe(tab_m.style.format("{:.3f}"))

    esq, dir_ = st.columns([1, 2])
    with esq:
        cm = np.array([[tn, fp], [fn, tp]])
        fig, ax = plt.subplots(figsize=(4, 3.6))
        ConfusionMatrixDisplay(cm, display_labels=NOMES_CLASSES).plot(
            ax=ax, values_format="d", colorbar=False)
        ax.set_title("Matriz de confusão (teste)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with dir_:
        if len(np.unique(y_te)) == 2:
            fpr, tpr, _ = roc_curve(y_te, R["p_te"])
            prc, rec, _ = precision_recall_curve(y_te, R["p_te"])
            ths = np.linspace(0.02, 0.98, 49)
            ss = [calcular_metricas(y_te, R["p_te"], t)[0] for t in ths]
            fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
            axs[0].plot(fpr, tpr)
            axs[0].plot([0, 1], [0, 1], "--", color="gray")
            axs[0].set_title("Curva ROC")
            axs[0].set_xlabel("1 − Especificidade")
            axs[0].set_ylabel("Sensibilidade")
            axs[1].plot(rec, prc)
            axs[1].set_title("Precisão–Recall")
            axs[1].set_xlabel("Sensibilidade")
            axs[1].set_ylabel("Precisão")
            axs[2].plot(ths, [s["Sensibilidade"] for s in ss], label="Sensibilidade")
            axs[2].plot(ths, [s["Especificidade"] for s in ss], label="Especificidade")
            axs[2].axvline(limiar, color="gray", ls="--")
            axs[2].set_title("Efeito do limiar")
            axs[2].set_xlabel("Limiar")
            axs[2].legend(fontsize=8)
            for ax in axs:
                ax.grid(alpha=0.25)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("O conjunto de teste tem só uma classe; curvas indisponíveis.")

    st.markdown("#### Erros e custo")
    custo = int(P("custo_fn")) * fn + fp
    custo_tudo_a = int(P("custo_fn")) * int((y_te == 1).sum())
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Falsos negativos (B perdido)", fn)
    e2.metric("Falsos positivos (falso alarme)", fp)
    e3.metric("Custo do modelo", custo)
    e4.metric("Custo se previsse sempre A", custo_tudo_a)

    base = max(np.mean(y_te == 0), np.mean(y_te == 1))
    sens, esp = met_te["Sensibilidade"], met_te["Especificidade"]
    st.markdown("#### Interpretação")
    st.markdown(
        f"- Prever sempre a classe maioritária daria acurácia de **{base:.3f}**; "
        f"o modelo obtém **{met_te['Acurácia']:.3f}**. "
        "Em classes desequilibradas, compare também a acurácia balanceada.\n"
        f"- Sensibilidade **{fmt(sens, 2)}**: de 100 janelas de Padrão B, o modelo "
        f"deteta cerca de {fmt(sens * 100 if not np.isnan(sens) else sens, 0)} "
        "e falha as restantes (falsos negativos).\n"
        f"- Especificidade **{fmt(esp, 2)}**: de 100 janelas de Padrão A, cerca de "
        f"{fmt((1 - esp) * 100 if not np.isnan(esp) else esp, 0)} geram falso alarme.\n"
        "- Baixar o limiar aumenta a sensibilidade mas aumenta os falsos alarmes.\n"
        "- Estes valores descrevem apenas dados sintéticos; **não têm significado clínico**."
    )

# ----------------------------- INCERTEZA -----------------------------
with t_inc:
    st.subheader("Incerteza e limites")
    st.slider("Reamostragens bootstrap", 100, 1000, DEFAULTS["n_boot"], step=100, key="n_boot")

    ic = ic_bootstrap(y_te, R["p_te"], pes_te, limiar, int(P("n_boot")), semente)
    st.markdown("**Intervalos de confiança a 95 % (bootstrap por doente, teste)**")
    linhas = [{"Métrica": k, "Valor": met_te[k], "IC 95% inferior": lo, "IC 95% superior": hi}
              for k, (lo, hi) in ic.items()]
    st.dataframe(pd.DataFrame(linhas).style.format(
        {"Valor": "{:.3f}", "IC 95% inferior": "{:.3f}", "IC 95% superior": "{:.3f}"}),
        hide_index=True)
    n_b_te = df.iloc[idx_te].loc[lambda d: d.classe == 1, "pessoa"].nunique()
    st.caption(f"O teste tem {len(np.unique(pes_te))} doentes, dos quais {n_b_te} com Padrão B. "
               "Poucos doentes produzem intervalos largos.")

    esq, dir_ = st.columns(2)
    with esq:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.hist(R["s_te"], bins=20)
        ax.set_xlabel("Desvio padrão das previsões das árvores")
        ax.set_ylabel("Nº de janelas")
        ax.set_title("Incerteza do modelo por janela")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with dir_:
        zona = float(np.mean((R["p_te"] > 0.35) & (R["p_te"] < 0.65)))
        st.metric("Janelas na zona incerta (0,35 a 0,65)", f"{zona:.0%}")
        st.caption("Janelas nesta zona seriam candidatas a revisão humana.")

    st.markdown("#### Limites deste estudo")
    st.markdown(
        "- Os sinais e os rótulos são criados pelo mesmo gerador: o modelo aprende "
        "as regras do simulador, não doença real.\n"
        "- Há poucos doentes; resultados mudam com a semente.\n"
        "- As características são simples e não substituem a análise morfológica do ECG.\n"
        "- Não há validação externa nem dados de outro equipamento.\n"
        "- Nenhum resultado desta aplicação deve apoiar decisões clínicas."
    )

# ----------------------------- EXPORTAR ------------------------------
with t_exp:
    st.subheader("Descarregar resultados")
    sub = pd.concat([
        pd.DataFrame({"Conjunto": "Validação", "Pessoa": pes_all[idx_va],
                      "Janela": df["janela"].to_numpy()[idx_va], "Classe real": y_va,
                      "Probabilidade de Padrão B": R["p_va"], "Incerteza (desvio árvores)": R["s_va"]}),
        pd.DataFrame({"Conjunto": "Teste", "Pessoa": pes_te,
                      "Janela": df["janela"].to_numpy()[idx_te], "Classe real": y_te,
                      "Probabilidade de Padrão B": R["p_te"], "Incerteza (desvio árvores)": R["s_te"]}),
    ], ignore_index=True)
    sub["Classe prevista"] = (sub["Probabilidade de Padrão B"] >= limiar).astype(int)

    parametros = {k: (list(P(k)) if isinstance(P(k), (list, tuple)) else P(k)) for k in DEFAULTS}
    exportacao = {
        "parametros": parametros,
        "limiar_usado": limiar,
        "metricas_teste": {k: (None if np.isnan(v) else float(v)) for k, v in met_te.items()},
        "metricas_validacao": {k: (None if np.isnan(v) else float(v)) for k, v in met_va.items()},
        "matriz_confusao_teste_[[TN,FP],[FN,TP]]": [[tn, fp], [fn, tp]],
        "acertos_teste": [int(tn + tp), int(len(y_te))],
        "deteccao_picos_R": {"algoritmo": metodo_p, "tolerancia_ms": int(tol_p * 1000),
                             "VP": p_vp, "FP": p_fp, "FN": p_fn,
                             "sensibilidade": None if np.isnan(sens_p) else float(sens_p),
                             "vpp": None if np.isnan(vpp_p) else float(vpp_p)},
        "versoes": versoes(),
        "impressao_digital": {"dados": fp_dados, "previsoes_teste": fp_prev},
        "aviso": "Dados e rótulos sintéticos; métricas sem significado clínico.",
    }
    relatorio = classification_report(
        y_te, (R["p_te"] >= limiar).astype(int), labels=[0, 1],
        target_names=NOMES_CLASSES, zero_division=0)

    c1, c2, c3, c4 = st.columns(4)
    c1.download_button("⬇️ Dados (CSV)", df.to_csv(index=False).encode("utf-8"),
                       "dados_ecg_sinteticos.csv", "text/csv")
    c2.download_button("⬇️ Previsões (CSV)", sub.to_csv(index=False).encode("utf-8"),
                       "previsoes.csv", "text/csv")
    c3.download_button("⬇️ Métricas e parâmetros (JSON)",
                       json.dumps(exportacao, ensure_ascii=False, indent=2),
                       "metricas_parametros.json", "application/json")
    c4.download_button("⬇️ Relatório (TXT)", relatorio,
                       "relatorio_classificacao.txt", "text/plain")
    st.code(relatorio, language="text")

st.divider()
st.caption("T11 | Demonstração académica de análise de séries temporais biomédicas.")
