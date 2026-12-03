# ============================================================
# INTERFAZ GRAFICA 
# LOGISTICA MEXICANA S.A. DE C.V.
# ============================================================


import os
import sys
import time

import importlib.util

import joblib
import pandas as pd
import streamlit as st


CARPETA = os.path.dirname(os.path.abspath(__file__))
os.chdir(CARPETA)
if CARPETA not in sys.path:
    sys.path.insert(0, CARPETA)

import config

# ------------------------------------------------------------
# CONFIGURACION DE LA PAGINA 
# ------------------------------------------------------------

st.set_page_config(
    page_title="Logistica Mexicana | Sistema Inteligente",
    page_icon="🚚",
    layout="wide",
)

# encabezado con degradado y tarjetas de metricas 
st.markdown(
    """
    <style>
    /* ---------- Aparicion suave de la pagina ---------- */
    @keyframes aparecer {
        from { opacity: 0; transform: translateY(10px); }
        to   { opacity: 1; transform: none; }
    }
    @keyframes flujo {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    .block-container { animation: aparecer .55s ease both; }

    /* ---------- Encabezado (degradado que se mueve muy lento) ---------- */
    .encabezado {
        background: linear-gradient(120deg, #DCE8FF, #E9E2FF, #FFE3EE, #DCE8FF);
        background-size: 250% 250%;
        animation: flujo 16s ease infinite;
        padding: 1.8rem 2.2rem;
        border-radius: 20px;
        margin-bottom: 1.4rem;
        box-shadow: 0 6px 24px rgba(108, 142, 245, .15);
    }
    .encabezado h1 { margin: 0; color: #2D3748; font-size: 2.1rem; letter-spacing: -.5px; }
    .encabezado p  { margin: .35rem 0 0 0; color: #5A6477; }

    /* ---------- Botones: se elevan al pasar el cursor ---------- */
    div.stButton > button {
        border-radius: 12px;
        padding: .6rem 1.5rem;
        font-weight: 600;
        border: 1px solid #D5E0FB;
        transition: transform .18s ease, box-shadow .18s ease, filter .18s ease;
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 18px rgba(108, 142, 245, .30);
        border-color: #6C8EF5;
    }
    div.stButton > button:active {
        transform: translateY(0) scale(.97);
        box-shadow: 0 2px 6px rgba(108, 142, 245, .25);
    }
    div.stButton > button[kind="primary"],
    button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #6C8EF5 0%, #9B8CF2 100%);
        border: none;
        color: #FFFFFF;
    }
    div.stButton > button[kind="primary"]:hover,
    button[data-testid="stBaseButton-primary"]:hover {
        filter: brightness(1.06);
    }

    /* ---------- Tarjetas y metricas: se levantan un poquito ---------- */
    div[data-testid="stMetric"], .tarjeta {
        background: #FFFFFF;
        border: 1px solid #E3EAFB;
        border-radius: 16px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 8px rgba(108, 142, 245, .10);
        transition: transform .2s ease, box-shadow .2s ease;
    }
    div[data-testid="stMetric"]:hover, .tarjeta:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 22px rgba(108, 142, 245, .20);
    }
    .tarjeta { animation: aparecer .45s ease both; }
    .etiqueta-riesgo {
        display: inline-block;
        padding: .4rem 1rem;
        border-radius: 999px;
        font-weight: 600;
    }

    /* ---------- Pestanas ---------- */
    button[data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        transition: background .2s ease;
    }
    button[data-baseweb="tab"]:hover { background: #EEF3FF; }
    button[data-baseweb="tab"] p { font-size: 1.02rem; font-weight: 600; }

    /* ---------- Deslizador: la bolita y la linea se mueven suaves ---------- */
    /* La linea azul original es un degradado (no se puede animar), asi que se
       reemplaza por una barra que "viaja" pegada a la bolita. */
    div[data-testid="stSlider"] [data-orientation="horizontal"][style*="relative"] {
        clip-path: inset(-70px -10px -45px -10px);
    }
    div[data-testid="stSlider"] [data-orientation="horizontal"][style*="relative"] > div:first-child {
        background: #DCE5FB !important;
        border-radius: 999px;
    }
    div[data-testid="stSlider"] [style*="left:"] {
        transition: left .3s cubic-bezier(.4, 0, .2, 1);
    }
    div[data-testid="stSlider"] [style*="left:"]::before {
        content: "";
        position: absolute;
        right: 50%;
        top: 50%;
        width: 2000px;
        height: 4px;
        transform: translateY(-50%);
        background: #6C8EF5;
        border-radius: 999px;
        z-index: -1;
    }

    /* ---------- Imagenes y tablas ---------- */
    div[data-testid="stImage"] img {
        border-radius: 14px;
        box-shadow: 0 4px 14px rgba(108, 142, 245, .15);
    }
    div[data-testid="stDataFrame"] {
        border-radius: 14px;
        overflow: hidden;
        box-shadow: 0 2px 8px rgba(108, 142, 245, .10);
    }
    </style>
    <div class="encabezado">
        <h1>🚚 Sistema Inteligente de Distribución</h1>
        <p>Logística Mexicana S.A. de C.V. · Predicción de retrasos y segmentación de envíos</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# FUNCIONES DE APOYO
# ------------------------------------------------------------

# La CNN necesita torchvision; si no esta instalado, se desactiva la casilla.
CNN_DISPONIBLE = importlib.util.find_spec("torchvision") is not None


def existe(ruta):
    return os.path.exists(ruta)


def ejecutar_pipeline(total_envios, usar_cnn):
    """Corre las actividades 1 a 5 usando los modulos del proyecto."""
    from generacion_datos import generar_datos
    from random_forest import entrenar_random_forest
    from kmeans import segmentar_kmeans
    from verificacion import verificar

    # El modulo generacion_datos lee este valor al ejecutarse.
    config.TOTAL_ENVIOS = total_envios
    config.configurar()

    inicio = time.time()
    barra = st.progress(0, text="Generando datos de envíos...")

    datos = generar_datos()
    barra.progress(20, text="Entrenando Random Forest...")

    entrenar_random_forest(datos)
    barra.progress(55, text="Segmentando con K-Means...")

    datos, k = segmentar_kmeans(datos)

    if usar_cnn:
        barra.progress(75, text="Entrenando la CNN (puede tardar)...")
        try:
            from cnn import entrenar_cnn
            entrenar_cnn()
        except ModuleNotFoundError as falta:
            st.warning(
                f"Se omitió la CNN porque falta instalar '{falta.name}'. "
                f"Instálalo con: pip install {falta.name}"
            )

    barra.progress(95, text="Verificando resultados...")
    verificar(datos, k)

    barra.progress(100, text="¡Listo!")

    return {
        "total": total_envios,
        "k": k,
        "segundos": time.time() - inicio,
        "retrasos": datos["retraso"].mean() * 100,
    }


@st.cache_resource
def cargar_modelos(marca_tiempo):
    """Carga los modelos guardados. 'marca_tiempo' fuerza recargar si se reentrena."""
    return (
        joblib.load("modelos/random_forest.joblib"),
        joblib.load("modelos/escalador.joblib"),
        joblib.load("modelos/kmeans.joblib"),
    )


# ------------------------------------------------------------
# PESTANAS
# ------------------------------------------------------------

tab_ejecutar, tab_resultados, tab_prediccion = st.tabs(
    ["⚙️ Ejecutar", "📊 Resultados", "🔮 Predicción"]
)

# ============================================================
# PESTANA 1: EJECUTAR
# ============================================================
with tab_ejecutar:
    st.subheader("Ejecutar el sistema")
    st.write(
        "Elige cuántos envíos simular y presiona el botón. "
        "Para probar rápido usa pocos envíos; el examen usa 1,000,000."
    )

    col1, col2 = st.columns([2, 1])

    with col1:
        total = st.select_slider(
            "Cantidad de envíos",
            options=[10_000, 50_000, 100_000, 500_000, 1_000_000],
            value=50_000,
            format_func=lambda v: f"{v:,}",
        )

    with col2:
        usar_cnn = st.checkbox(
            "Incluir CNN (MNIST)",
            value=False,
            disabled=not CNN_DISPONIBLE,
            help="Descarga MNIST y entrena 5 épocas. Es la parte más lenta.",
        )
        if not CNN_DISPONIBLE:
            st.caption("Para activarla instala: `pip install torchvision`")

    if st.button("🚀 Ejecutar sistema", type="primary"):
        try:
            st.session_state["ultimo"] = ejecutar_pipeline(total, usar_cnn)
            st.success("Sistema ejecutado correctamente. Revisa la pestaña Resultados.")
        except Exception as error:
            st.error(f"Ocurrió un error: {error}")

    if "ultimo" in st.session_state:
        u = st.session_state["ultimo"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Envíos procesados", f"{u['total']:,}")
        m2.metric("Retrasos", f"{u['retrasos']:.1f}%")
        m3.metric("Clusters (k)", u["k"])
        m4.metric("Tiempo", f"{u['segundos']:.0f} s")

# ============================================================
# PESTANA 2: RESULTADOS
# ============================================================
with tab_resultados:
    if not existe("resultados/comparacion_random_forest.csv"):
        st.info("Todavía no hay resultados. Ve a la pestaña **Ejecutar** y corre el sistema.")
    else:
        # ---------- Random Forest ----------
        st.subheader("🌲 Random Forest")

        comparacion = pd.read_csv("resultados/comparacion_random_forest.csv", index_col="modelo")
        mejor = comparacion["f1"].idxmax()
        fila = comparacion.loc[mejor]

        st.caption(f"Mejor modelo según F1-score: **{mejor}**")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Accuracy", f"{fila['accuracy']:.3f}")
        c2.metric("Precision", f"{fila['precision']:.3f}")
        c3.metric("Recall", f"{fila['recall']:.3f}")
        c4.metric("F1-score", f"{fila['f1']:.3f}")
        c5.metric("ROC-AUC", f"{fila['roc_auc']:.3f}")

        izq, der = st.columns(2)

        with izq:
            st.markdown("**Comparación de configuraciones**")
            st.dataframe(comparacion.round(4), use_container_width=True)
            if existe("resultados/importancia_variables.csv"):
                st.markdown("**Importancia de variables**")
                importancias = pd.read_csv("resultados/importancia_variables.csv")
                st.bar_chart(importancias.set_index("variable")["importancia"], color="#6C8EF5")

        with der:
            if existe("resultados/matriz_confusion.png"):
                st.markdown("**Matriz de confusión**")
                st.image("resultados/matriz_confusion.png", use_container_width=True)

        st.divider()

        # ---------- K-Means ----------
        st.subheader("🧩 K-Means")

        if existe("resultados/evaluacion_k.csv"):
            a, b = st.columns(2)
            with a:
                if existe("resultados/seleccion_k.png"):
                    st.markdown("**Selección de k (codo y silhouette)**")
                    st.image("resultados/seleccion_k.png", use_container_width=True)
            with b:
                st.markdown("**Evaluación por k**")
                st.dataframe(
                    pd.read_csv("resultados/evaluacion_k.csv", index_col="k").round(4),
                    use_container_width=True,
                )

        if existe("resultados/perfil_clusters.csv"):
            st.markdown("**Perfil de cada cluster**")
            st.dataframe(
                pd.read_csv("resultados/perfil_clusters.csv", index_col="cluster").round(2),
                use_container_width=True,
            )

        g1, g2 = st.columns(2)
        with g1:
            if existe("resultados/segmentacion_kmeans.png"):
                st.image("resultados/segmentacion_kmeans.png", use_container_width=True)
        with g2:
            if existe("resultados/segmentacion_pca.png"):
                st.image("resultados/segmentacion_pca.png", use_container_width=True)

        # ---------- CNN (solo si se ejecuto) ----------
        if existe("resultados/prediccion_cnn.png"):
            st.divider()
            st.subheader("🧠 CNN")
            st.image("resultados/prediccion_cnn.png", width=300)

# ============================================================
# PESTANA 3: PREDICCION INDIVIDUAL
# ============================================================
with tab_prediccion:
    st.subheader("Predecir el riesgo de un envío")

    MODELOS = ["random_forest", "escalador", "kmeans"]

    if not all(existe(f"modelos/{m}.joblib") for m in MODELOS):
        st.info("Primero ejecuta el sistema para entrenar los modelos.")
    else:
        marca = os.path.getmtime("modelos/random_forest.joblib")
        modelo_rf, escalador, modelo_kmeans = cargar_modelos(marca)

        f1c, f2c = st.columns(2)

        with f1c:
            distancia = st.slider("Distancia (km)", 1, 1500, 500)
            peso = st.slider("Peso (kg)", 0.1, 40.0, 20.0)
            paquetes = st.slider("Número de paquetes", 1, 20, 5)

        with f2c:
            trafico = st.slider("Nivel de tráfico (1 = bajo, 10 = alto)", 1, 10, 5)
            preparacion = st.slider("Horas de preparación", 0.1, 12.0, 2.0)

        if st.button("🔮 Predecir", type="primary"):
            # Las columnas deben llamarse igual y estar en el mismo orden
            # que durante el entrenamiento (config.VARIABLES).
            envio = pd.DataFrame(
                [[distancia, peso, trafico, preparacion, paquetes]],
                columns=config.VARIABLES,
            )

            probabilidad = modelo_rf.predict_proba(envio)[0, 1]
            cluster = int(modelo_kmeans.predict(escalador.transform(envio))[0])

            if probabilidad < 0.30:
                nivel, fondo, texto = "Riesgo bajo", "#DFF5E6", "#1E7B45"
            elif probabilidad < 0.60:
                nivel, fondo, texto = "Riesgo medio", "#FFF1D6", "#9A6700"
            else:
                nivel, fondo, texto = "Riesgo alto", "#FFE1E1", "#B42318"

            r1, r2, r3 = st.columns(3)
            r1.metric("Probabilidad de retraso", f"{probabilidad * 100:.1f}%")
            r2.metric("Cluster asignado", cluster)
            r3.markdown(
                f"<div class='tarjeta'><span class='etiqueta-riesgo' "
                f"style='background:{fondo};color:{texto}'>{nivel}</span></div>",
                unsafe_allow_html=True,
            )
            st.progress(float(probabilidad))
