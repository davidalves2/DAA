"""T/M/O treatment blocks for the 311 base — pure, stateless builders.

Pre-registered in docs/plano_melhorias.md §9 (30 Nov 2026), before any run.
Run from the repo root. Nothing is fitted: every column is a deterministic
function of a row, so the blocks are fold-safe by construction.

Corrections to the original D6 brief (verified against INS2019_questionario.txt):
  * IN45 is the age the person STOPPED smoking (T7.2), not onset; IN47 is onset.
  * Deriving status from SK2_ESTADO/IN45_ESTADO mislabels 236 occasional smokers,
    so SMOKER_STATUS comes from IN43 instead.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path('data')

THEMAS_WORK = {'Escolaridade e trabalho'}
THEMAS_REPRO = {'Saúde reprodutiva'}
THEMAS_HEALTH = {
    'Estado de saúde e doenças crónicas',
    'Limitações físicas e sensoriais',
    'Autonomia no dia a dia',
    'Dor e saúde mental',
    'Utilização de cuidados de saúde',
    'Necessidades de saúde não satisfeitas',
    'Medidas corporais',
}
HA1 = [f'HA1{c}' for c in 'ABCDEFG']
MOEDA = ['IN55', 'IN56', 'IN57', 'IN59']
CAP_MOEDA = 1000.0  # plausibility constant, NOT a questionnaire maximum


def _dominios():
    """Map raw variable code -> domain, from the tracked summary CSV."""
    resumo = pd.read_csv(DATA / 'resumo_variaveis.csv')
    out = {}
    for cod, tema in zip(resumo['Coluna'], resumo['Contexto']):
        if tema in THEMAS_WORK:
            dominio = 'WORK'
        elif tema in THEMAS_REPRO:
            dominio = 'REPRO'
        elif tema in THEMAS_HEALTH:
            dominio = 'HEALTH'
        else:
            dominio = 'OTHER'
        out[str(cod)] = dominio
    return out


def _codigo_base(col, codigos):
    """Recover the raw code behind an encoded/one-hot column name."""
    nome = col[:-7] if col.endswith('_ESTADO') else col
    if nome in codigos:
        return nome
    candidatos = [c for c in codigos if nome.startswith(c + '_')]
    return max(candidatos, key=len) if candidatos else None


def build_T(df):
    """Tobacco constructs (5 columns) from the already-encoded 311 base."""
    in43 = df['IN43'].to_numpy(dtype=np.float64)
    status = np.where(in43 == -2, -1.0, np.where(in43 >= 2, 2.0, in43))
    sk2 = df['SK2'].to_numpy(dtype=np.float64)
    in45 = df['IN45'].to_numpy(dtype=np.float64)
    return pd.DataFrame({
        'SMOKER_STATUS': status,
        'SK2_VAL': np.where(sk2 >= 0, sk2, 0.0),
        'SK2_ANS': (sk2 >= 0).astype(float),
        'IN45_VAL': np.where(in45 >= 0, in45, 0.0),
        'IN45_ANS': (in45 >= 0).astype(float),
    }, index=df.index)


def build_M(train_X):
    """Per-domain N/A counts (4 columns), definition M2.

    Column sets are derived ONCE from the training columns and reused for any
    other frame via the returned `aplicar`. `-1` in integer ordinal/_ESTADO
    columns, `-3` in HA1A..HA1G, and `*_Não aplicável` one-hots are counted.
    Float numeric `-1` (missing), `IMC`, derived counts and the target are not.
    """
    dominios = _dominios()
    colunas = {d: [] for d in ('WORK', 'REPRO', 'HEALTH', 'OTHER')}
    for col in train_X.columns:
        cod = _codigo_base(col, dominios)
        if cod is None:
            continue
        if pd.api.types.is_integer_dtype(train_X[col]):
            colunas[dominios[cod]].append(col)

    def aplicar(df):
        out = {}
        for dominio, cols in colunas.items():
            total = np.zeros(len(df), dtype=np.float64)
            for c in cols:
                x = df[c].to_numpy()
                if c.endswith('_Não aplicável'):
                    total += (x == 1)
                else:
                    total += (x == -1)
                    if c in HA1:
                        total += (x == -3)
            out[f'N_NAO_APLICAVEL_{dominio}'] = total
        return pd.DataFrame(out, index=df.index)

    return aplicar, colunas


def build_O(df):
    """Outlier caps/flags (9 columns) for the four money variables on 311.

    `PE7` is absent from the 311 base (removed by NB02 §4.1). `-1` means the
    NB02 `fillna` sentinel and is left unchanged, never flagged as high.
    """
    out = {}
    flags = []
    for c in MOEDA:
        x = df[c].to_numpy(dtype=np.float64)
        valido = x >= 0
        out[f'{c}_CAP'] = np.where(valido, np.minimum(x, CAP_MOEDA), x)
        flag = (valido & (x > CAP_MOEDA)).astype(float)
        out[f'F_HIGH_{c}'] = flag
        flags.append(flag)
    out['N_HIGH'] = sum(flags)
    return pd.DataFrame(out, index=df.index)
