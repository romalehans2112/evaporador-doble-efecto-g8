import streamlit as st
import numpy as np
import pandas as pd
from scipy.optimize import fsolve
import matplotlib.pyplot as plt

# ==============================================================================
# CONFIGURACIÓN DE PÁGINA
# ==============================================================================
st.set_page_config(
    page_title="Simulador Evaporador Doble Efecto - Grupo 8 UNAC",
    page_icon="🧪",
    layout="wide"
)

# ==============================================================================
# FUNCIONES TERMODINÁMICAS Y CINÉTICAS (Ecuaciones 4 a 13 del estudio)
# ==============================================================================
def temp_saturacion(P):
    """Ec. (9): Temperatura de saturación del vapor (°C) en función de P (kPa)."""
    if P < 34.0:
        return 32.5515 * (P ** 0.2898) - 17.7778
    else:
        return 39.0514 * (P ** 0.2382) - 17.7778

def entalpia_vapor(T):
    """Ec. (10a): Entalpía específica de vapor saturado (kJ/kg)."""
    return 2509.2888 + 1.6747 * T

def entalpia_condensado(T):
    """Ec. (10b): Entalpía específica de líquido condensado saturado (kJ/kg)."""
    return 4.1868 * T

def entalpia_jugo(T, w):
    """Ec. (8): Entalpía específica del jugo de tomate (kJ/kg)."""
    return (4.184 - 2.9337 * w) * T

def constante_cinetica_licopeno(T, w):
    """Ec. (13): Constante cinética de degradación de licopeno k_i (h^-1)."""
    return 0.121238 * np.exp(1.88 * (1.0 - w)) * np.exp(-2317.0 / (T + 273.15))

def degradacion_licopeno(y_in, T, w, M, W_L):
    """Ec. (12): Concentración de licopeno a la salida (g lic / kg ss)."""
    k_i = constante_cinetica_licopeno(T, w)
    tau_ss = M / W_L
    y_out = y_in / (1.0 + k_i * tau_ss)
    return y_out, k_i, tau_ss

# ==============================================================================
# MÓDULO 1: SOLUCIONADOR GLOBAL ACOPLADO (E-2 + E-1 EN CONTRACORRIENTE)
# ==============================================================================
def resolver_tren_global(W_L3, w_L3, T_L3, w_L1, P_1, P_2, P_S, M_1, M_2, y_L3):
    # Balances globales exactos (Ec. 1 y 5)
    S_total = W_L3 * w_L3
    W_L1 = S_total / w_L1
    W_VT = W_L3 - W_L1

    # Temperaturas y entalpías fijadas por presiones (EPE = 0)
    T_1 = temp_saturacion(P_1)
    T_2 = temp_saturacion(P_2)
    T_S = temp_saturacion(P_S)

    H_V1 = entalpia_vapor(T_1)
    H_C1 = entalpia_condensado(T_1)
    H_V2 = entalpia_vapor(T_2)
    H_VS = entalpia_vapor(T_S)
    H_CS = entalpia_condensado(T_S)

    H_L3 = entalpia_jugo(T_L3, w_L3)
    H_L1 = entalpia_jugo(T_1, w_L1)

    # Sistema no lineal de 5 ecuaciones: x = [W_L2, w_L2, W_V2, W_V1, W_S]
    def ecuaciones(x):
        W_L2, w_L2, W_V2, W_V1, W_S = x
        H_L2 = entalpia_jugo(T_2, w_L2)
        Q_1 = W_S * (H_VS - H_CS)
        Q_2 = W_V1 * (H_V1 - H_C1)

        r1 = (W_L3 - W_L2 - W_V2) / W_L3
        r2 = (W_L3 * w_L3 - W_L2 * w_L2) / S_total
        r3 = (W_L3 * H_L3 - W_L2 * H_L2 - W_V2 * H_V2 + Q_2) / (W_L3 * H_V2)
        r4 = (W_L2 - W_L1 - W_V1) / W_L3
        r5 = (W_L2 * H_L2 - W_L1 * H_L1 - W_V1 * H_V1 + Q_1) / (W_L3 * H_V1)
        return [r1, r2, r3, r4, r5]

    x0 = [W_L3 - 0.5 * W_VT, S_total / (W_L3 - 0.5 * W_VT), 0.5 * W_VT, 0.5 * W_VT, 0.55 * W_VT]
    sol, info, ier, msg = fsolve(ecuaciones, x0, xtol=1e-12, maxfev=5000, full_output=True)

    W_L2, w_L2, W_V2, W_V1, W_S = sol
    residuo_norma = np.linalg.norm(ecuaciones(sol), ord=2)

    H_L2 = entalpia_jugo(T_2, w_L2)
    Q_1_kJh = W_S * (H_VS - H_CS)
    Q_2_kJh = W_V1 * (H_V1 - H_C1)
    Q_1_kW = Q_1_kJh / 3600.0
    Q_2_kW = Q_2_kJh / 3600.0

    dT_1 = T_S - T_1
    dT_2 = T_1 - T_2
    UA_1 = Q_1_kJh / dT_1 if dT_1 > 0 else np.nan
    UA_2 = Q_2_kJh / dT_2 if dT_2 > 0 else np.nan
    economia_E = W_VT / W_S

    # Cinética de licopeno en serie (E-2 -> E-1)
    y_L2, k_2, tau_2 = degradacion_licopeno(y_L3, T_2, w_L2, M_2, W_L2)
    y_L1, k_1, tau_1 = degradacion_licopeno(y_L2, T_1, w_L1, M_1, W_L1)

    return {
        "ier": ier, "nfev": info["nfev"], "residuo": residuo_norma,
        "W_L1": W_L1, "W_L2": W_L2, "W_V1": W_V1, "W_V2": W_V2, "W_S": W_S,
        "w_L2": w_L2, "T_1": T_1, "T_2": T_2, "T_S": T_S,
        "H_L3": H_L3, "H_L2": H_L2, "H_L1": H_L1,
        "H_V2": H_V2, "H_V1": H_V1, "H_VS": H_VS, "H_C1": H_C1, "H_CS": H_CS,
        "Q_1_kW": Q_1_kW, "Q_2_kW": Q_2_kW, "dT_1": dT_1, "dT_2": dT_2,
        "UA_1": UA_1, "UA_2": UA_2, "E": economia_E,
        "y_L2": y_L2, "k_2": k_2, "tau_2": tau_2,
        "y_L1": y_L1, "k_1": k_1, "tau_1": tau_1
    }

# ==============================================================================
# MÓDULO 2: FRONTERA AISLADA E-1 (IC-1 + E-1)
# ==============================================================================
def resolver_modulo_E1(W_L2, w_L2, T_L2, w_L1_obj, P_1, P_S, M_1, y_L2):
    T_1 = temp_saturacion(P_1)
    T_S = temp_saturacion(P_S)
    W_L1 = (W_L2 * w_L2) / w_L1_obj
    W_V1 = W_L2 - W_L1

    H_L2 = entalpia_jugo(T_L2, w_L2)
    H_L1 = entalpia_jugo(T_1, w_L1_obj)
    H_V1 = entalpia_vapor(T_1)
    H_VS = entalpia_vapor(T_S)
    H_CS = entalpia_condensado(T_S)

    Q_1_kJh = W_L1 * H_L1 + W_V1 * H_V1 - W_L2 * H_L2
    Q_1_kW = Q_1_kJh / 3600.0
    W_S = Q_1_kJh / (H_VS - H_CS)
    dT_1 = T_S - T_1
    UA_1 = Q_1_kJh / dT_1 if dT_1 > 0 else np.nan
    y_L1, k_1, tau_1 = degradacion_licopeno(y_L2, T_1, w_L1_obj, M_1, W_L1)

    return {
        "T_1": T_1, "T_S": T_S, "W_L1": W_L1, "W_V1": W_V1,
        "Q_1_kW": Q_1_kW, "W_S": W_S, "UA_1": UA_1,
        "y_L1": y_L1, "k_1": k_1, "tau_1": tau_1
    }

# ==============================================================================
# INTERFAZ DE USUARIO (SIDEBAR + TABS)
# ==============================================================================
st.title("🧪 Simulador Estacionario de Evaporador de Doble Efecto (Jugo de Tomate)")
st.markdown(
    "**Universidad Nacional del Callao (UNAC) – Facultad de Ingeniería Química (Grupo 8)** | "
    "Modelo fenomenológico estacionario en contracorriente con cinética de degradación de licopeno."
)

with st.sidebar:
    st.header("⚙️ Parámetros de Operación")
    st.subheader("1. Alimentación Fresca (Efecto E-2)")
    W_L3 = st.number_input("Caudal másico W_L3 (kg/h)", min_value=100.0, max_value=5000.0, value=800.0, step=10.0)
    brix_L3 = st.number_input("Concentración inicial (°Brix)", min_value=1.0, max_value=20.0, value=5.0, step=0.5)
    T_L3 = st.number_input("Temperatura entrada T_L3 (°C)", min_value=10.0, max_value=80.0, value=30.0, step=1.0)
    y_L3 = st.number_input("Licopeno inicial y_L3 (g lic / kg ss)", min_value=1.0, max_value=50.0, value=10.0, step=0.5)

    st.subheader("2. Especificación Producto y Presiones")
    brix_L1 = st.number_input("Concentración final objetivo (°Brix)", min_value=10.0, max_value=45.0, value=30.0, step=0.5)
    P_1 = st.slider("Presión 1er Efecto P_1 (kPa)", min_value=15.0, max_value=100.0, value=35.0, step=1.0)
    P_2 = st.slider("Presión 2do Efecto P_2 (kPa)", min_value=7.0, max_value=50.0, value=15.0, step=1.0)
    P_S = st.slider("Presión Vapor Vivo P_S (kPa)", min_value=80.0, max_value=300.0, value=125.0, step=5.0)

    st.subheader("3. Retención de Masa (Holdup)")
    M_1 = st.number_input("Masa retenida E-1, M_1 (kg)", min_value=50.0, max_value=2000.0, value=500.0, step=25.0)
    M_2 = st.number_input("Masa retenida E-2, M_2 (kg)", min_value=50.0, max_value=2000.0, value=500.0, step=25.0)

w_L3 = brix_L3 / 100.0
w_L1 = brix_L1 / 100.0

# Ejecución del modelo global
res = resolver_tren_global(W_L3, w_L3, T_L3, w_L1, P_1, P_2, P_S, M_1, M_2, y_L3)

# Auditoría física automática
if res["ier"] != 1 or res["dT_1"] <= 0 or res["dT_2"] <= 0 or res["W_L2"] <= res["W_L1"]:
    st.error(
        "⚠️ **Alerta de Inviabilidad Termodinámica o Numérica:** Verifique que $P_S > P_1 > P_2$ "
        "para garantizar caídas térmicas positivas ($\Delta T_1 > 0$ y $\Delta T_2 > 0$)."
    )
    st.stop()

# Pestañas principales
tab1, tab2, tab3 = st.tabs([
    "📊 1. Tren Global Acoplado (E-1 + E-2)",
    "🔬 2. Frontera Aislada E-1 y Contraste DWSIM",
    "📈 3. Análisis de Sensibilidad Paramétrica"
])

# ==============================================================================
# TAB 1: TREN GLOBAL ACOPLADO
# ==============================================================================
with tab1:
    st.success(
        f"✅ Convergencia numérica alcanzada en **{res['nfev']} evaluaciones** "
        f"(Norma residual euclidiana: `{res['residuo']:.2e}`)."
    )

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Concentrado (W_L1)", f"{res['W_L1']:.2f} kg/h", f"{brix_L1:.1f} °Brix")
    col2.metric("Vapor Vivo (W_S)", f"{res['W_S']:.2f} kg/h", f"T_S = {res['T_S']:.2f} °C")
    col3.metric("Economía de Vapor (E)", f"{res['E']:.3f} kg/kg")
    col4.metric("Carga Calandria Q_1", f"{res['Q_1_kW']:.2f} kW", f"UA_1 = {res['UA_1']:,.0f} kJ/h°C")
    perdida_lic = (1.0 - res["y_L1"] / y_L3) * 100.0
    col5.metric("Licopeno Final (y_L1)", f"{res['y_L1']:.4f} g/kg ss", f"-{perdida_lic:.3f} %", delta_color="inverse")

    st.subheader("Tabla de Balances Completos de Corrientes y Equipos")
    df_corrientes = pd.DataFrame([
        {
            "Corriente / Equipo": "Alimentación fresca (W_L3)",
            "Caudal (kg/h)": round(W_L3, 3),
            "Fracción sólidos (kg/kg)": round(w_L3, 5),
            "Temp. (°C)": round(T_L3, 3),
            "Presión (kPa)": round(P_2, 2),
            "Entalpía esp. (kJ/kg)": round(res["H_L3"], 2),
            "Observación / Parámetro": f"Flujo sólidos = {W_L3*w_L3:.3f} kg SS/h"
        },
        {
            "Corriente / Equipo": "Licor intermedio (W_L2)",
            "Caudal (kg/h)": round(res["W_L2"], 3),
            "Fracción sólidos (kg/kg)": round(res["w_L2"], 5),
            "Temp. (°C)": round(res["T_2"], 3),
            "Presión (kPa)": round(P_2, 2),
            "Entalpía esp. (kJ/kg)": round(res["H_L2"], 2),
            "Observación / Parámetro": f"tau_SS,2 = {res['tau_2']:.4f} h | y_L2 = {res['y_L2']:.4f} g/kg ss"
        },
        {
            "Corriente / Equipo": "Producto concentrado (W_L1)",
            "Caudal (kg/h)": round(res["W_L1"], 3),
            "Fracción sólidos (kg/kg)": round(w_L1, 5),
            "Temp. (°C)": round(res["T_1"], 3),
            "Presión (kPa)": round(P_1, 2),
            "Entalpía esp. (kJ/kg)": round(res["H_L1"], 2),
            "Observación / Parámetro": f"tau_SS,1 = {res['tau_1']:.4f} h | y_L1 = {res['y_L1']:.4f} g/kg ss"
        },
        {
            "Corriente / Equipo": "Vapor secundario E-2 (W_V2)",
            "Caudal (kg/h)": round(res["W_V2"], 3),
            "Fracción sólidos (kg/kg)": 0.0,
            "Temp. (°C)": round(res["T_2"], 3),
            "Presión (kPa)": round(P_2, 2),
            "Entalpía esp. (kJ/kg)": round(res["H_V2"], 2),
            "Observación / Parámetro": "Condensación externa"
        },
        {
            "Corriente / Equipo": "Vapor secundario E-1 (W_V1)",
            "Caudal (kg/h)": round(res["W_V1"], 3),
            "Fracción sólidos (kg/kg)": 0.0,
            "Temp. (°C)": round(res["T_1"], 3),
            "Presión (kPa)": round(P_1, 2),
            "Entalpía esp. (kJ/kg)": round(res["H_V1"], 2),
            "Observación / Parámetro": f"Q_2 = {res['Q_2_kW']:.2f} kW | UA_2 = {res['UA_2']:,.1f} kJ/(h·°C)"
        },
        {
            "Corriente / Equipo": "Vapor vivo caldera (W_S)",
            "Caudal (kg/h)": round(res["W_S"], 3),
            "Fracción sólidos (kg/kg)": 0.0,
            "Temp. (°C)": round(res["T_S"], 3),
            "Presión (kPa)": round(P_S, 2),
            "Entalpía esp. (kJ/kg)": round(res["H_VS"], 2),
            "Observación / Parámetro": f"Q_1 = {res['Q_1_kW']:.2f} kW | UA_1 = {res['UA_1']:,.1f} kJ/(h·°C)"
        }
    ])
    st.dataframe(df_corrientes, use_container_width=True, hide_index=True)

    csv_global = df_corrientes.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Descargar Balances del Tren Global (CSV)",
        data=csv_global,
        file_name="balances_tren_global_doble_efecto.csv",
        mime="text/csv"
    )

# ==============================================================================
# TAB 2: FRONTERA AISLADA E-1 Y CONTRASTE DWSIM
# ==============================================================================
with tab2:
    st.subheader("Verificación Computacional Modular del Primer Efecto (IC-1 + E-1)")
    st.info(
        "Este módulo evalúa la sección de alta concentración con especificaciones fijas de referencia "
        "y permite contrastar directamente con los resultados del simulador DWSIM v8.7.1 (NRTL agua-sacarosa)."
    )

    c1, c2, c3 = st.columns(3)
    W_L2_iso = c1.number_input("Alimentación intermedia W_L2 (kg/h)", value=466.67, step=5.0)
    w_L2_iso = c2.number_input("Fracción sólidos w_L2 (kg/kg)", value=0.085714, format="%.6f")
    T_L2_iso = c3.number_input("Temp. alimentación T_L2 (°C)", value=54.02, step=0.5)

    res_e1 = resolver_modulo_E1(W_L2_iso, w_L2_iso, T_L2_iso, 0.29970, 35.0, 125.0, M_1, 9.9939)

    df_dwsim = pd.DataFrame([
        {"Variable / Parámetro": "Potencia térmica Q_1 (kW)", "DWSIM (NRTL)": 225.503, "Python (29.970 °Brix)": round(res_e1["Q_1_kW"], 3), "Desviación (%)": f"{abs(res_e1['Q_1_kW']-225.503)/225.503*100:.3f} %"},
        {"Variable / Parámetro": "Temp. ebullición T_1 (°C)", "DWSIM (NRTL)": 73.188, "Python (29.970 °Brix)": round(res_e1["T_1"], 3), "Desviación (%)": f"ΔT = {abs(res_e1['T_1']-73.188):.3f} °C"},
        {"Variable / Parámetro": "Producto concentrado W_L1 (kg/h)", "DWSIM (NRTL)": 133.467, "Python (29.970 °Brix)": round(res_e1["W_L1"], 3), "Desviación (%)": f"{abs(res_e1['W_L1']-133.467)/133.467*100:.3f} %"},
        {"Variable / Parámetro": "Vapor secundario W_V1 (kg/h)", "DWSIM (NRTL)": 333.203, "Python (29.970 °Brix)": round(res_e1["W_V1"], 3), "Desviación (%)": f"{abs(res_e1['W_V1']-333.203)/333.203*100:.3f} %"},
        {"Variable / Parámetro": "Vapor vivo requerido W_S (kg/h)", "DWSIM (NRTL)": 361.755, "Python (29.970 °Brix)": round(res_e1["W_S"], 3), "Desviación (%)": f"{abs(res_e1['W_S']-361.755)/361.755*100:.3f} %"},
        {"Variable / Parámetro": "Coeficiente global-área UA_1 (kJ/h°C)", "DWSIM (NRTL)": 25094.1, "Python (29.970 °Brix)": round(res_e1["UA_1"], 1), "Desviación (%)": f"{abs(res_e1['UA_1']-25094.1)/25094.1*100:.3f} %"}
    ])
    st.dataframe(df_dwsim, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 3: ANÁLISIS DE SENSIBILIDAD PARAMÉTRICA
# ==============================================================================
with tab3:
    st.subheader("Barridos Univariables de Presión (P_1) y Caudal Intermedio (W_L2)")

    # Panel A: Barrido de P_1 (20 a 60 kPa)
    presiones = np.arange(20.0, 65.0, 5.0)
    datos_P1 = []
    for p in presiones:
        r = resolver_modulo_E1(466.67, 0.085714, 54.02, 0.30, p, 125.0, M_1, 9.9939)
        datos_P1.append({
            "P_1 (kPa)": p, "T_1 (°C)": round(r["T_1"], 2),
            "Q_1 (kW)": round(r["Q_1_kW"], 2), "W_S (kg/h)": round(r["W_S"], 2),
            "y_L1 (g/kg ss)": round(r["y_L1"], 4)
        })
    df_P1 = pd.DataFrame(datos_P1)

    # Panel B: Barrido de W_L2 (350 a 600 kg/h)
    caudales = [350.0, 400.0, 450.0, 466.67, 500.0, 550.0, 600.0]
    datos_WL2 = []
    for w_in in caudales:
        r = resolver_modulo_E1(w_in, 0.085714, 54.02, 0.30, 35.0, 125.0, M_1, 9.9939)
        datos_WL2.append({
            "W_L2 (kg/h)": w_in, "W_L1 (kg/h)": round(r["W_L1"], 2),
            "Q_1 (kW)": round(r["Q_1_kW"], 2), "W_S (kg/h)": round(r["W_S"], 2),
            "tau_SS,1 (h)": round(r["tau_1"], 3), "y_L1 (g/kg ss)": round(r["y_L1"], 4)
        })
    df_WL2 = pd.DataFrame(datos_WL2)

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        st.markdown("**(a) Sensibilidad a Presión P_1 (W_L2 = 466,67 kg/h)**")
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        ax1.plot(df_P1["P_1 (kPa)"], df_P1["y_L1 (g/kg ss)"], color="#1f4e78", marker="o", label="Licopeno y_L1")
        ax1.set_xlabel("Presión de operación P_1 (kPa)")
        ax1.set_ylabel("Licopeno y_L1 (g/kg ss)", color="#1f4e78")
        ax1.grid(True, linestyle="--", alpha=0.5)
        ax1_t = ax1.twinx()
        ax1_t.plot(df_P1["P_1 (kPa)"], df_P1["T_1 (°C)"], color="#8b0000", linestyle="--", marker="s", label="Temp. T_1")
        ax1_t.set_ylabel("Temperatura T_1 (°C)", color="#8b0000")
        st.pyplot(fig1)
        st.dataframe(df_P1, use_container_width=True, hide_index=True)

    with col_g2:
        st.markdown("**(b) Sensibilidad a Caudal W_L2 (P_1 = 35 kPa)**")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.plot(df_WL2["W_L2 (kg/h)"], df_WL2["W_S (kg/h)"], color="black", marker="o", label="Vapor vivo W_S")
        ax2.set_xlabel("Caudal de alimentación W_L2 (kg/h)")
        ax2.set_ylabel("Vapor vivo W_S (kg/h)", color="black")
        ax2.grid(True, linestyle="--", alpha=0.5)
        ax2_t = ax2.twinx()
        ax2_t.plot(df_WL2["W_L2 (kg/h)"], df_WL2["y_L1 (g/kg ss)"], color="#1f4e78", linestyle="--", marker="^", label="Licopeno y_L1")
        ax2_t.set_ylabel("Licopeno y_L1 (g/kg ss)", color="#1f4e78")
        st.pyplot(fig2)
        st.dataframe(df_WL2, use_container_width=True, hide_index=True)
