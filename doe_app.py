"""
doe_app.py — con semáforo de confianza integrado
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from doe_utils import (
    train_or_load_model, get_importances, build_doe_row,
    build_factorial_grid, latin_hypercube_sample,
    predict_with_uncertainty, CONTROLLABLE_VARS,
)

st.set_page_config(layout="wide", page_title="DOE — Energía Hornos")
st.title("DOE interactivo — Consumo de Energía (KW/Tal)")

MAE_TEST = 17.79  # MAE real del modelo en test (cod3.py)

# ── Cargar modelo ─────────────────────────────────────────────────────────────
with st.spinner("Cargando modelo..."):
    try:
        rf, X_train, y_train, train_medians, features = train_or_load_model()
    except Exception as e:
        st.error(f"Error: {e}")
        st.stop()

importances = get_importances(rf, features)

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("Modelo")
st.sidebar.caption("Mismo preprocesado y parámetros que cod3.py")
st.sidebar.markdown(f"""
| Métrica | Valor |
|---|---|
| Variables | {len(features)} |
| R² test | **0.6672** |
| MAE test | **{MAE_TEST} KW/Tal** |
| MAPE test | **3.1%** |
| Árboles | 500 |
""")
st.sidebar.markdown("---")
st.sidebar.subheader("Variables controlables")
for v in CONTROLLABLE_VARS:
    st.sidebar.write(f"• **{v}** (imp: {importances.get(v,0):.3f})")
st.sidebar.markdown("---")
st.sidebar.caption(
    "Las 47 variables restantes se fijan en la mediana del conjunto de "
    "entrenamiento. Así la predicción es coherente con el modelo completo."
)

# ── Rangos p1-p99 del TRAIN ───────────────────────────────────────────────────
vars_ranges = {}
for v in CONTROLLABLE_VARS:
    vars_ranges[v] = (float(X_train[v].quantile(0.01)),
                      float(X_train[v].quantile(0.99)))

# ── Semáforo ──────────────────────────────────────────────────────────────────
def semaforo(pred_val, std_val):
    ci_lo = pred_val - 1.96 * std_val
    ci_hi = pred_val + 1.96 * std_val
    amp   = ci_hi - ci_lo

    if std_val <= 20 and amp <= 80:
        color  = "success"
        icono  = "✅"
        titulo = "Predicción confiable"
        detalle = (f"El modelo conoce bien esta zona del proceso. "
                   f"Error típico del modelo: ±{MAE_TEST:.0f} KW/Tal.")
    elif std_val <= 40 and amp <= 160:
        color  = "warning"
        icono  = "⚠️"
        titulo = "Precaución — confianza moderada"
        detalle = (f"Combinación poco frecuente en el histórico. "
                   f"Intervalo 95%: {ci_lo:.0f}–{ci_hi:.0f} KW/Tal ({amp:.0f} de amplitud). "
                   f"Úsala como orientación, no para decisiones críticas.")
    else:
        color  = "error"
        icono  = "🔴"
        titulo = "Baja confianza — el modelo está extrapolando"
        detalle = (f"Esta combinación es rara en el histórico de entrenamiento. "
                   f"Intervalo 95%: {ci_lo:.0f}–{ci_hi:.0f} KW/Tal ({amp:.0f} de amplitud). "
                   f"Ajusta los valores hacia rangos más habituales del proceso.")

    return color, icono, titulo, detalle, ci_lo, ci_hi

# ── Predicción en tiempo real ─────────────────────────────────────────────────
st.header("Predicción en tiempo real")
st.caption(
    "Ajusta las 4 variables controlables. "
    "El resto del contexto (47 variables) se mantiene en condiciones históricas típicas."
)

ctrl_vals = {}
col_a, col_b = st.columns(2)
for i, v in enumerate(CONTROLLABLE_VARS):
    lo, hi  = vars_ranges[v]
    default = float(max(lo, min(hi, train_medians[v])))
    container = col_a if i % 2 == 0 else col_b
    with container:
        sl_col, num_col = st.columns([3, 1])
        with sl_col:
            st.slider(v, lo, hi, default, key=f"sl_{v}")
        with num_col:
            st.number_input("", min_value=lo, max_value=hi,
                            value=default, key=f"ni_{v}", format="%.3f")
        ctrl_vals[v] = float(st.session_state.get(f"ni_{v}",
                             st.session_state.get(f"sl_{v}", default)))

X_input = build_doe_row(ctrl_vals, train_medians, features)
pred, std = predict_with_uncertainty(rf, X_input)
pred_val, std_val = float(pred[0]), float(std[0])
media_hist = float(y_train.mean())

# Métricas principales
m1, m2, m3 = st.columns(3)
m1.metric("Predicción (KW/Tal)", f"{pred_val:.1f}")
m2.metric("Incertidumbre (± std)", f"{std_val:.1f}",
          help="Desacuerdo entre los 500 árboles. Alto = zona poco vista en entrenamiento.")
m3.metric("vs media histórica", f"{pred_val - media_hist:+.1f}", delta_color="inverse")

# Semáforo de confianza
color, icono, titulo, detalle, ci_lo, ci_hi = semaforo(pred_val, std_val)
st.markdown("**Confianza de esta predicción**")
if color == "success":
    st.success(f"{icono} **{titulo}** — {detalle}")
elif color == "warning":
    st.warning(f"{icono} **{titulo}** — {detalle}")
else:
    st.error(f"{icono} **{titulo}** — {detalle}")

st.markdown("---")

# ── Importancia controlables ──────────────────────────────────────────────────
with st.expander("Importancia de las 4 variables controlables dentro del modelo"):
    ctrl_imp   = importances[CONTROLLABLE_VARS].sort_values()
    total_ctrl = ctrl_imp.sum()
    fig_i, ax_i = plt.subplots(figsize=(7, 3))
    bars = ax_i.barh(ctrl_imp.index, ctrl_imp.values, color="#2E75B6", height=0.5)
    for bar, val in zip(bars, ctrl_imp.values):
        ax_i.text(val + 0.001, bar.get_y() + bar.get_height()/2,
                  f"{val:.3f}", va="center", fontsize=9)
    ax_i.set_xlabel("Importancia (Gini)")
    ax_i.set_title(
        f"Las 4 controlables = {total_ctrl*100:.1f}% de la importancia total\n"
        f"El {(1-total_ctrl)*100:.1f}% restante son variables no controlables"
    )
    st.pyplot(fig_i)

st.markdown("---")

# ── DOE ───────────────────────────────────────────────────────────────────────
st.header("Generar DOE")
doe_type = st.radio("Tipo de DOE",
    ["Latin Hypercube (recomendado)", "Factorial completo (2 niveles = 16 runs)"])
n_lhs = st.number_input("Muestras LHS", min_value=20, max_value=2000, value=200)

if st.button("Ejecutar DOE"):
    if "Factorial" in doe_type:
        X_doe, ctrl_doe = build_factorial_grid(vars_ranges, train_medians, features, levels=2)
    else:
        X_doe, ctrl_doe = latin_hypercube_sample(vars_ranges, train_medians,
                                                  features, n_samples=int(n_lhs))

    preds_doe, stds_doe = predict_with_uncertainty(rf, X_doe)
    ctrl_doe["pred_KW_Tal"]       = preds_doe
    ctrl_doe["incertidumbre_std"] = stds_doe

    # Clasificar confianza de cada run
    def clasif(row):
        amp = 1.96 * row["incertidumbre_std"] * 2
        if row["incertidumbre_std"] <= 20 and amp <= 80:   return "Verde"
        if row["incertidumbre_std"] <= 40 and amp <= 160:  return "Amarillo"
        return "Rojo"
    ctrl_doe["confianza"] = ctrl_doe.apply(clasif, axis=1)

    tab1, tab2, tab3 = st.tabs(["📋 Tabla", "🏆 Top 10 menor consumo", "📊 Análisis"])

    with tab1:
        st.dataframe(ctrl_doe, use_container_width=True)
        st.download_button("⬇ Descargar CSV",
                           ctrl_doe.to_csv(index=False).encode("utf-8"),
                           "doe_results.csv")
        # Resumen de confianza
        cont = ctrl_doe["confianza"].value_counts()
        c1, c2, c3 = st.columns(3)
        c1.metric("Runs confiables (Verde)",   cont.get("Verde", 0))
        c2.metric("Runs precaución (Amarillo)", cont.get("Amarillo", 0))
        c3.metric("Runs baja confianza (Rojo)", cont.get("Rojo", 0))

    with tab2:
        # Solo mostrar top 10 con confianza Verde o Amarillo
        confiables = ctrl_doe[ctrl_doe["confianza"] != "Rojo"]
        if len(confiables) == 0:
            st.warning("Todos los runs tienen baja confianza. Reduce el rango de variables.")
            confiables = ctrl_doe
        top10 = confiables.nsmallest(10, "pred_KW_Tal").reset_index(drop=True)
        top10.index += 1
        st.dataframe(top10, use_container_width=True)
        ahorro = media_hist - top10["pred_KW_Tal"].iloc[0]
        st.success(
            f"Mejor combinación confiable: **{top10['pred_KW_Tal'].iloc[0]:.1f} KW/Tal** "
            f"— ahorro potencial vs media histórica: **{ahorro:.1f} KW/Tal/t**"
        )
        st.caption(
            "⚠️ El ahorro asume que las 47 variables no controlables permanecen "
            "en condiciones históricas típicas."
        )

    with tab3:
        # Sensibilidad
        st.subheader("Sensibilidad por variable controlable")
        sens = {}
        for v in CONTROLLABLE_VARS:
            lo_v, hi_v = vars_ranges[v]
            base_ctrl  = {x: float(train_medians[x]) for x in CONTROLLABLE_VARS}
            r_lo = build_doe_row({**base_ctrl, v: lo_v}, train_medians, features)
            r_hi = build_doe_row({**base_ctrl, v: hi_v}, train_medians, features)
            p_lo, _ = predict_with_uncertainty(rf, r_lo)
            p_hi, _ = predict_with_uncertainty(rf, r_hi)
            sens[v]  = float(p_hi[0] - p_lo[0])

        sens_df = (pd.DataFrame.from_dict(sens, orient="index", columns=["Δ KW/Tal"])
                     .sort_values("Δ KW/Tal"))
        colors  = ["#1F7A1F" if v < 0 else "#C00000" for v in sens_df["Δ KW/Tal"]]
        fig_s, ax_s = plt.subplots(figsize=(7, 3))
        ax_s.barh(sens_df.index, sens_df["Δ KW/Tal"], color=colors, height=0.5)
        ax_s.axvline(0, color="black", lw=0.8)
        for i, (idx, row) in enumerate(sens_df.iterrows()):
            offset = 0.8 if row["Δ KW/Tal"] >= 0 else -0.8
            ax_s.text(row["Δ KW/Tal"] + offset, i,
                      f"{row['Δ KW/Tal']:+.1f}", va="center", fontsize=9)
        ax_s.set_xlabel("Δ KW/Tal (mín → máx histórico)")
        ax_s.set_title("Verde = baja consumo al subir | Rojo = sube consumo al subir")
        st.pyplot(fig_s)

        # Distribución
        st.subheader("Distribución de predicciones del DOE")
        verde_runs    = ctrl_doe[ctrl_doe["confianza"] == "Verde"]["pred_KW_Tal"]
        amarillo_runs = ctrl_doe[ctrl_doe["confianza"] == "Amarillo"]["pred_KW_Tal"]
        rojo_runs     = ctrl_doe[ctrl_doe["confianza"] == "Rojo"]["pred_KW_Tal"]
        fig_h, ax_h = plt.subplots(figsize=(7, 3))
        if len(verde_runs):
            ax_h.hist(verde_runs, bins=25, color="#1F7A1F", alpha=0.7, label=f"Verde ({len(verde_runs)})")
        if len(amarillo_runs):
            ax_h.hist(amarillo_runs, bins=25, color="#BA7517", alpha=0.7, label=f"Amarillo ({len(amarillo_runs)})")
        if len(rojo_runs):
            ax_h.hist(rojo_runs, bins=25, color="#A32D2D", alpha=0.5, label=f"Rojo ({len(rojo_runs)})")
        ax_h.axvline(media_hist, color="black", lw=1.5, ls="--",
                     label=f"Media histórica ({media_hist:.0f})")
        ax_h.set_xlabel("KW/Tal predicho")
        ax_h.set_ylabel("Frecuencia")
        ax_h.legend(fontsize=9)
        ax_h.set_title("Coloreado por nivel de confianza")
        st.pyplot(fig_h)

        st.subheader("Estadísticas (solo runs confiables Verde+Amarillo)")
        st.dataframe(confiables["pred_KW_Tal"].describe().to_frame("KW/Tal").style.format("{:.2f}"))


# ═══════════════════════════════════════════════════════════════════════════════
# SECCIÓN: PREDICCIÓN CON COLADAS REALES DEL TEST SET
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.header("Predicción sobre coladas reales del test set")
st.caption(
    "Selecciona una colada del 20% final (test set). "
    "La app autocompleta las 51 variables con sus valores reales y predice el consumo. "
    "También muestra qué parte del error viene de las variables no controlables."
)

@st.cache_data
def cargar_test_set():
    """Carga y devuelve el test set completo con metadata."""
    import pandas as pd
    import numpy as np
    from sklearn.preprocessing import LabelEncoder

    DROP = ['Fecha','Colada','Fecha Inicio','Fecha Fin','Codigo Acero',
            'Energia KWH','Energía Total','CARGA STD','PAM STD','EE STD',
            'Tiempo Neto STD','Prod STD','Ut Lanza 1 Oxigeno',
            'Ut Lanza 2 Oxigeno','Ut Lanza 3 Oxigeno','Demora > 10min']
    TARGET = 'Energia KW/Tal'

    df_raw = pd.read_excel('hornopue.xlsx')
    df = df_raw.drop(columns=DROP, errors='ignore').copy()
    le = LabelEncoder()
    for c in ['Familia','Escuadra (turno)']:
        if c in df.columns:
            df[c] = le.fit_transform(df[c].astype(str))
    for c in ['CaO','SiO2','FeO','MgO','BAS2','AI2O3','BasIII']:
        if c in df.columns:
            df[c] = df[c].fillna(df[c].median())
    df.dropna(subset=[TARGET], inplace=True)
    df.columns = df.columns.str.strip()
    df = df.reset_index(drop=True)

    n_train = int(len(df) * 0.8)
    df_test     = df.iloc[n_train:].reset_index(drop=True)
    df_raw_test = df_raw.iloc[n_train:n_train+len(df_test)].reset_index(drop=True)

    y_test = df_test[TARGET]
    X_test = df_test.drop(columns=[TARGET]).select_dtypes(include=[np.number]).fillna(df_test.median(numeric_only=True))

    return X_test, y_test, df_raw_test

X_test_full, y_test_full, meta_test = cargar_test_set()

coladas_ids  = meta_test['Colada'].tolist() if 'Colada' in meta_test.columns else list(range(len(X_test_full)))
fechas_test  = meta_test['Fecha'].dt.strftime('%Y-%m-%d').tolist() if 'Fecha' in meta_test.columns else [''] * len(X_test_full)

# ── Selector ──────────────────────────────────────────────────────────────────
sel_col1, sel_col2 = st.columns(2)
with sel_col1:
    idx_slider = st.slider(
        "Colada por índice en test set",
        min_value=1, max_value=len(X_test_full), value=1,
        help=f"El test set tiene {len(X_test_full)} coladas (las últimas del dataset)"
    )
    idx_sel = idx_slider - 1

with sel_col2:
    colada_input = st.number_input(
        "O busca por número de colada",
        min_value=int(min(coladas_ids)),
        max_value=int(max(coladas_ids)),
        value=int(coladas_ids[0]),
        step=1,
    )
    # Si el usuario cambió el número de colada, tiene prioridad
    if colada_input in coladas_ids:
        idx_por_id = coladas_ids.index(colada_input)
        if idx_por_id != idx_sel:
            idx_sel = idx_por_id

# ── Info de la colada seleccionada ───────────────────────────────────────────
colada_id   = coladas_ids[idx_sel]
fecha_str   = fechas_test[idx_sel]
real_val    = float(y_test_full.iloc[idx_sel])
X_row_real  = X_test_full.iloc[[idx_sel]][features]

st.markdown(f"**Colada #{colada_id}** | Fecha: {fecha_str} | "
            f"Índice test: {idx_sel+1}/{len(X_test_full)}")

# ── Predicción 1: 51 variables reales ────────────────────────────────────────
pred_51, std_51 = predict_with_uncertainty(rf, X_row_real)
pred_51_val = float(pred_51[0])
std_51_val  = float(std_51[0])
error_51    = pred_51_val - real_val
error_abs_51 = abs(error_51)

# ── Predicción 2: 4 controlables reales + 47 medianas del train ──────────────
ctrl_reales = {v: float(X_row_real[v].iloc[0]) for v in CONTROLLABLE_VARS}
X_row_ctrl  = build_doe_row(ctrl_reales, train_medians, features)
pred_ctrl, std_ctrl = predict_with_uncertainty(rf, X_row_ctrl)
pred_ctrl_val = float(pred_ctrl[0])
std_ctrl_val  = float(std_ctrl[0])
error_ctrl    = pred_ctrl_val - real_val

# ── Resultados ────────────────────────────────────────────────────────────────
st.subheader("Resultado de la predicción")

col_r, col_p51, col_pctrl = st.columns(3)
col_r.metric("Consumo real", f"{real_val:.1f} KW/Tal")
col_p51.metric(
    "Predicción (51 vars reales)",
    f"{pred_51_val:.1f} KW/Tal",
    delta=f"{error_51:+.1f}",
    delta_color="inverse",
    help="Usa los 51 valores reales de esta colada — máxima precisión posible del modelo"
)
col_pctrl.metric(
    "Predicción (4 ctrl + contexto típico)",
    f"{pred_ctrl_val:.1f} KW/Tal",
    delta=f"{error_ctrl:+.1f}",
    delta_color="inverse",
    help="Usa solo las 4 variables controlables reales; las otras 47 van con mediana del train — lo que ve el DOE"
)

# Semáforo para la predicción con 51 vars
color_51, icono_51, titulo_51, detalle_51, ci_lo_51, ci_hi_51 = semaforo(pred_51_val, std_51_val)
if color_51 == "success":
    st.success(f"{icono_51} **{titulo_51}** — {detalle_51}")
elif color_51 == "warning":
    st.warning(f"{icono_51} **{titulo_51}** — {detalle_51}")
else:
    st.error(f"{icono_51} **{titulo_51}** — {detalle_51}")

# ── Desglose del error ────────────────────────────────────────────────────────
st.subheader("Desglose del error")
impacto_no_ctrl = abs(pred_51_val - pred_ctrl_val)
st.markdown(f"""
| | Valor | Interpretación |
|---|---|---|
| Error con 51 vars reales | **{error_abs_51:.1f} KW/Tal** | Error real del modelo en esta colada |
| Error con solo 4 ctrl | **{abs(error_ctrl):.1f} KW/Tal** | Lo que ve el operador en el DOE |
| Impacto de vars no controlables | **{impacto_no_ctrl:.1f} KW/Tal** | Diferencia que generan las 47 vars de contexto |
| MAE promedio del modelo (test) | **{MAE_TEST:.1f} KW/Tal** | Error típico esperado |
""")

pct_inexplicable = impacto_no_ctrl / max(real_val, 1) * 100
if impacto_no_ctrl > 30:
    st.warning(
        f"En esta colada, las variables no controlables (productividad, tiempos, etc.) "
        f"generaron una diferencia de **{impacto_no_ctrl:.1f} KW/Tal** ({pct_inexplicable:.1f}% del consumo real). "
        f"El operador no podría haber anticipado ese desvío solo con las 4 variables controlables."
    )
else:
    st.info(
        f"En esta colada, el contexto no controlable fue cercano al típico "
        f"(diferencia de {impacto_no_ctrl:.1f} KW/Tal). "
        f"El DOE habría dado una estimación representativa."
    )

# ── Valores reales de las 4 controlables vs medianas ─────────────────────────
with st.expander("Ver valores reales de las 4 variables controlables vs mediana histórica"):
    comp_data = []
    for v in CONTROLLABLE_VARS:
        val_real = float(X_row_real[v].iloc[0])
        val_med  = float(train_medians[v])
        desv     = val_real - val_med
        comp_data.append({
            "Variable": v,
            "Valor en esta colada": round(val_real, 3),
            "Mediana histórica (train)": round(val_med, 3),
            "Desviación": round(desv, 3),
        })
    st.dataframe(pd.DataFrame(comp_data).set_index("Variable"), use_container_width=True)