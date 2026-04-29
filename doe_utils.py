"""
doe_utils.py
============
Usa EXACTAMENTE el mismo modelo que cod3.py (51 variables, mismo preprocesado,
split temporal 80/20). El DOE solo varía las 4 variables controlables;
las 47 restantes se fijan en la mediana del conjunto de ENTRENAMIENTO
(no del total — evita data leakage).

Así la predicción del DOE es coherente con el R²=0.6672 del modelo original.
"""
import json
import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# ── Configuración idéntica a cod3.py ─────────────────────────────────────────
TARGET    = "Energia KW/Tal"
SLAG_COLS = ["CaO","SiO2","FeO","MgO","BAS2","AI2O3","BasIII"]
CAT_COLS  = ["Familia","Escuadra (turno)"]
DROP_COLS = ["Fecha","Colada","Fecha Inicio","Fecha Fin","Codigo Acero",
             "Energia KWH","Energía Total","CARGA STD","PAM STD","EE STD",
             "Tiempo Neto STD","Prod STD","Ut Lanza 1 Oxigeno",
             "Ut Lanza 2 Oxigeno","Ut Lanza 3 Oxigeno","Demora > 10min"]

# Variables que el operador puede controlar
CONTROLLABLE_VARS = [
    "PAM Tec Kg/Tal",
    "Reposición HOTHEEL",
    "Carga Metalica Total",
    "Potencia MW",
]


def _preprocess(path_xlsx: str):
    """Preprocesado idéntico a cod3.py. Devuelve X, y, df limpio."""
    df_raw = pd.read_excel(path_xlsx)
    df = df_raw.drop(columns=DROP_COLS, errors="ignore").copy()

    # Imputación slag con mediana (igual que cod3)
    for col in SLAG_COLS:
        if col in df.columns and df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)

    # Encoding categóricas
    le = LabelEncoder()
    for col in CAT_COLS:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))

    df.dropna(subset=[TARGET], inplace=True)
    df.columns = df.columns.str.strip()
    df = df.reset_index(drop=True)

    y = df[TARGET]
    X = df.drop(columns=[TARGET]).select_dtypes(include=[np.number])
    X = X.fillna(X.median())
    return X, y, df


def train_or_load_model(path_xlsx="hornopue.xlsx",
                        model_path="rf_model_cod3.joblib",
                        meta_path="rf_model_cod3_meta.json"):
    """
    Entrena (o carga) el modelo con el preprocesado exacto de cod3.py.
    Devuelve: rf, X_train, y_train, train_medians, feature_list
    """
    X, y, df = _preprocess(path_xlsx)

    n_train  = int(len(X) * 0.80)
    X_train  = X.iloc[:n_train]
    y_train  = y.iloc[:n_train]

    # Medianas calculadas SOLO sobre train (sin data leakage)
    train_medians = X_train.median()

    try:
        rf = load(model_path)
        with open(meta_path) as f:
            meta = json.load(f)
        # Verificar que las features coinciden
        if meta.get("features") != X.columns.tolist():
            raise ValueError("Features no coinciden, re-entrenando...")
    except Exception:
        rf = RandomForestRegressor(
            n_estimators=500, max_features="sqrt",
            min_samples_split=5, min_samples_leaf=2,
            n_jobs=-1, random_state=42, oob_score=True,
        )
        rf.fit(X_train, y_train)
        dump(rf, model_path)
        with open(meta_path, "w") as f:
            json.dump({"features": X.columns.tolist(),
                       "n_train": n_train,
                       "oob_score": rf.oob_score_}, f)

    return rf, X_train, y_train, train_medians, X.columns.tolist()


def get_importances(rf, feature_names):
    return pd.Series(rf.feature_importances_,
                     index=feature_names).sort_values(ascending=False)


def build_doe_row(controllable_values: dict, train_medians: pd.Series,
                  feature_names: list) -> pd.DataFrame:
    """
    Construye una fila de predicción:
    - Variables controlables: valor dado por el usuario
    - Variables no controlables: mediana del TRAIN (no del total)
    Esto es lo correcto: el contexto 'típico' es el histórico de entrenamiento.
    """
    row = train_medians.copy()
    for var, val in controllable_values.items():
        if var in row.index:
            row[var] = val
    return pd.DataFrame([row])[feature_names]


def build_factorial_grid(vars_ranges: dict, train_medians: pd.Series,
                         feature_names: list, levels: int = 2) -> pd.DataFrame:
    """Genera grilla factorial con las variables controlables."""
    import itertools
    keys  = list(vars_ranges.keys())
    grids = [np.linspace(lo, hi, levels) for lo, hi in vars_ranges.values()]
    combos = list(itertools.product(*grids))
    ctrl_df = pd.DataFrame(combos, columns=keys)

    # Completar con medianas del train
    full_rows = []
    base = train_medians.copy()
    for _, row in ctrl_df.iterrows():
        r = base.copy()
        for v in keys:
            r[v] = row[v]
        full_rows.append(r)
    return pd.DataFrame(full_rows)[feature_names], ctrl_df


def latin_hypercube_sample(vars_ranges: dict, train_medians: pd.Series,
                           feature_names: list, n_samples: int = 100):
    """Genera muestreo LHS con las variables controlables."""
    from scipy.stats import qmc
    keys     = list(vars_ranges.keys())
    sampler  = qmc.LatinHypercube(d=len(keys))
    sample   = sampler.random(n=n_samples)
    arr      = qmc.scale(sample,
                         [vars_ranges[k][0] for k in keys],
                         [vars_ranges[k][1] for k in keys])
    ctrl_df  = pd.DataFrame(arr, columns=keys)

    base = train_medians.copy()
    full_rows = []
    for _, row in ctrl_df.iterrows():
        r = base.copy()
        for v in keys:
            r[v] = row[v]
        full_rows.append(r)
    return pd.DataFrame(full_rows)[feature_names], ctrl_df


def predict_with_uncertainty(rf, X_df: pd.DataFrame):
    """Media y std de predicciones por árbol."""
    preds     = rf.predict(X_df)
    all_preds = np.vstack([est.predict(X_df) for est in rf.estimators_])
    std       = all_preds.std(axis=0)
    return preds, std