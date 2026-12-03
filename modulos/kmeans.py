# ============================================================
# ACTIVIDAD 3. APRENDIZAJE NO SUPERVISADO: K-MEANS
#
# MODIFICACION 3: en lugar de fijar k = 3, se evalua un rango de
# valores con el metodo del codo (inercia) y el coeficiente de
# silhouette, y se elige el k con mejor silhouette. Ademas, los
# grupos se visualizan con PCA en 2 componentes.
# ============================================================

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import config


def _elegir_k(X_escalado):
    """Evalua k en [K_MIN, K_MAX] y devuelve el k con mejor silhouette."""
    print("\nEVALUANDO NUMERO DE CLUSTERS...")

    indices = pd.Series(range(len(X_escalado))).sample(
        min(config.MUESTRA_SILHOUETTE, len(X_escalado)),
        random_state=config.SEMILLA,
    ).values
    muestra = X_escalado[indices]

    filas = []
    for k in range(config.K_MIN, config.K_MAX + 1):
        modelo = KMeans(n_clusters=k, random_state=config.SEMILLA, n_init=10)
        etiquetas = modelo.fit_predict(muestra)
        filas.append({
            "k": k,
            "inercia": modelo.inertia_,
            "silhouette": silhouette_score(muestra, etiquetas),
        })

    evaluacion = pd.DataFrame(filas).set_index("k")

    print(evaluacion.round(4))

    evaluacion.to_csv("resultados/evaluacion_k.csv")

    # Grafica: codo + silhouette.
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
    ejes[0].plot(evaluacion.index, evaluacion["inercia"], marker="o")
    ejes[0].set_title("Metodo del codo")
    ejes[0].set_xlabel("k")
    ejes[0].set_ylabel("Inercia")
    ejes[1].plot(evaluacion.index, evaluacion["silhouette"], marker="o", color="green")
    ejes[1].set_title("Coeficiente de silhouette")
    ejes[1].set_xlabel("k")
    ejes[1].set_ylabel("Silhouette")
    plt.tight_layout()
    plt.savefig("resultados/seleccion_k.png")
    plt.close()

    k_elegido = int(evaluacion["silhouette"].idxmax())
    print("\nK ELEGIDO (mejor silhouette):", k_elegido)

    return k_elegido


def segmentar_kmeans(datos):
    """Segmenta los envios y agrega 'cluster'. Devuelve (datos, k)."""
    print("\n" + "=" * 65)
    print("ACTIVIDAD 3: K-MEANS")
    print("=" * 65)

    variables = config.VARIABLES

    X_kmeans = datos[variables]

    escalador = StandardScaler()
    X_escalado = escalador.fit_transform(X_kmeans)

    k = _elegir_k(X_escalado)

    modelo_kmeans = KMeans(
        n_clusters=k,
        random_state=config.SEMILLA,
        n_init=10,
    )

    datos["cluster"] = modelo_kmeans.fit_predict(X_escalado)

    print("\nCANTIDAD POR CLUSTER:")
    print(datos["cluster"].value_counts().sort_index())

    # Perfil de cada cluster.
    perfil = datos.groupby("cluster")[variables + ["retraso"]].mean()
    perfil["porcentaje_retrasos"] = datos.groupby("cluster")["retraso"].mean() * 100

    print("\nPERFILES DE CLUSTERS:")
    print(perfil)

    perfil.to_csv("resultados/perfil_clusters.csv")

    # Grafica de dispersion original (distancia vs peso).
    muestra = datos.sample(min(15000, len(datos)), random_state=config.SEMILLA)

    plt.figure(figsize=(9, 6))
    plt.scatter(
        muestra["distancia_km"],
        muestra["peso_kg"],
        c=muestra["cluster"],
        alpha=0.5,
    )
    plt.xlabel("Distancia km")
    plt.ylabel("Peso kg")
    plt.title("Segmentacion de envios")
    plt.savefig("resultados/segmentacion_kmeans.png")
    plt.close()

    # Grafica con PCA (2 componentes).
    pca = PCA(n_components=2, random_state=config.SEMILLA)
    componentes = pca.fit_transform(escalador.transform(muestra[variables]))

    plt.figure(figsize=(9, 6))
    plt.scatter(
        componentes[:, 0],
        componentes[:, 1],
        c=muestra["cluster"],
        alpha=0.5,
    )
    plt.xlabel(f"Componente 1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
    plt.ylabel(f"Componente 2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")
    plt.title("Segmentacion de envios (PCA)")
    plt.savefig("resultados/segmentacion_pca.png")
    plt.close()

    joblib.dump(modelo_kmeans, "modelos/kmeans.joblib")
    joblib.dump(escalador, "modelos/escalador.joblib")

    datos.to_csv("resultados/envios_segmentados.csv", index=False)

    return datos, k
