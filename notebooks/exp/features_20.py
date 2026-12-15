"""20 engineered features (professor's suggestion: ~20, curated, not 170).

Every column is a deterministic row-wise function of the 339 base: target-free,
fold-safe by construction, no statistic fitted on the data. Grouped by construct
so each one has a readable meaning.

A. milestones from declared ages (4)
B. pregnancy / fertility (3)
C. household composition (4)
D. health burden (4)
E. function and exercise (3)
F. health-service use (2)
"""
import numpy as np
import pandas as pd

CAND = ['IN2', 'IN3', 'IN4', 'IN25', 'IN26', 'IN45', 'IN47']
PC = ['PC1A', 'PC1B', 'PC1C', 'PC1D', 'PC1E']
HA = ['HA1A', 'HA1B', 'HA1C', 'HA1D', 'HA1E', 'HA1F', 'HA1G']
MH = [f'MH1{c}' for c in 'ABCDEFGH']
AM = ['AM1', 'AM2', 'AM3', 'AM4', 'AM5', 'AM6A', 'AM6B', 'AM7']


def build_20(df):
    f = pd.DataFrame(index=df.index)

    # A. milestones: age-like answers give lower bounds on the current age
    cand = df[CAND].to_numpy(dtype=np.float64)
    inf = np.where(cand >= 15, cand, np.nan)
    f['idade_n_cand'] = (~np.isnan(inf)).sum(axis=1)
    f['idade_max_cand'] = np.where(f.idade_n_cand > 0, np.nanmax(inf, axis=1), -1)
    f['idade_span'] = np.where(f.idade_n_cand > 1,
                               np.nanmax(inf, axis=1) - np.nanmin(inf, axis=1), -1)
    f['idade_fonte'] = np.where(np.isnan(inf).all(axis=1), -1,
                                np.nanargmax(np.where(np.isnan(inf), -1, inf), axis=1))

    # B. pregnancy: IN24 is years since the last pregnancy (only asked to women
    # with a pregnancy, ages 15-59), so its presence is itself informative
    in24 = df['IN24'].to_numpy(dtype=np.float64)
    f['IN24_ANS'] = (in24 >= 0).astype(float)
    f['IN24_mais15'] = np.where(in24 >= 0, in24 + 15, -1)
    base_idade = np.maximum(df['IDADE_MINIMA'].to_numpy(dtype=np.float64), 15)
    f['IN24_ratio'] = np.where(in24 >= 0, in24 / base_idade, -1)

    # C. household composition
    n = np.maximum(df['HHNBPERS_COD'].to_numpy(dtype=np.float64), 1)
    f['HH_ratio_ativos'] = df['HH_ACT'].to_numpy(dtype=np.float64) / n
    f['HH_ratio_criancas'] = df['HHNBPERS_0_13_COD'].to_numpy(dtype=np.float64) / n
    f['HH_ratio_inativos'] = df['HH_INACT'].to_numpy(dtype=np.float64) / n
    f['HH_dependentes'] = df['HHNBPERS_COD'].to_numpy(dtype=np.float64) - df['HH_ACT'].to_numpy(dtype=np.float64)

    # D. health burden, normalised by the declared minimum age
    decadas = np.maximum((df['IDADE_MINIMA'].to_numpy(dtype=np.float64) - 15) / 10, 1)
    f['N_doencas_por_decada'] = df['N_DOENCAS'].to_numpy(dtype=np.float64) / decadas
    f['N_dificuldades_por_decada'] = df['N_DIFICULDADES'].to_numpy(dtype=np.float64) / decadas
    mh = np.where(df[MH].to_numpy(dtype=np.float64) >= 0, df[MH].to_numpy(dtype=np.float64), 0)
    f['MH_soma'] = mh.sum(axis=1)
    pn = np.where(df[['PN1', 'PN2']].to_numpy(dtype=np.float64) >= 0,
                  df[['PN1', 'PN2']].to_numpy(dtype=np.float64), 0)
    f['PN_soma'] = pn.sum(axis=1)

    # E. function and exercise
    aut = df[PC + HA].to_numpy(dtype=np.float64)
    f['autonomia_grave'] = (aut >= 2).sum(axis=1)
    pe6 = df['PE6'].to_numpy(dtype=np.float64)
    pe7 = df['PE7'].to_numpy(dtype=np.float64)
    f['PE_minutos_semana'] = np.where((pe6 >= 0) & (pe7 >= 0), pe6 * pe7, -1)
    f['PE_sedentario_h'] = np.where(df['PE9'].to_numpy(dtype=np.float64) >= 0,
                                    df['PE9'].to_numpy(dtype=np.float64) / 60, -1)

    # F. health-service use
    ho12 = df['HO12_COD'].to_numpy(dtype=np.float64)
    ho34 = df['HO34_COD'].to_numpy(dtype=np.float64)
    f['N_consultas'] = np.where((ho12 >= 0) & (ho34 >= 0), ho12 + ho34, -1)
    am = df[AM].to_numpy(dtype=np.float64)
    f['AM_contagem'] = (am >= 1).sum(axis=1)

    assert f.shape[1] == 20, f.shape
    return f


# top-12 by XGB gain among the 20 (combo_screen.py); the 5-fold gate gave
# +0.0057 with 5/5 folds (combo_oof.py). Used by the ordinal view.
TOP12 = ['HH_ratio_criancas', 'HH_ratio_inativos', 'IN24_mais15', 'autonomia_grave',
         'N_dificuldades_por_decada', 'HH_ratio_ativos', 'IN24_ratio', 'HH_dependentes',
         'idade_max_cand', 'PE_sedentario_h', 'idade_n_cand', 'idade_fonte']
