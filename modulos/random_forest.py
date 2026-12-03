# ============================================================
# ACTIVIDAD 2. APRENDIZAJE SUPERVISADO: RANDOM FOREST
#
# MODIFICACION 2: se comparan dos configuraciones (la original y
# una ajustada) y se agrega ROC-AUC, que es mas confiable que el
# accuracy cuando las clases no estan perfectamente balanceadas.
# Se conserva y guarda el modelo con mejor F1-score.
# ============================================================

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import train_test_split

import config

CONFIGURACIONES = {
    "original": dict(
        n_estimators=100,
        max_depth=18,
        min_samples_split=10,
        min_samples_leaf=5,
    ),
    "ajustado": dict(
        n_estimators=200,
        max_depth=12,
        min_samples_split=20,
        min_samples_leaf=10,
    ),
}


def _crear_modelo(parametros):
    return RandomForestClassifier(
        class_weight="balanced",
        random_state=config.SEMILLA,
        n_jobs=-1,
        **parametros,
    )


def entrenar_random_forest(datos):
    """Compara configuraciones, guarda y devuelve el mejor Random Forest."""
    print("\n" + "=" * 65)
    print("ACTIVIDAD 2: RANDOM FOREST")
    print("=" * 65)

    variables = config.VARIABLES

    X = datos[variables]
    y = datos["retraso"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=config.SEMILLA,
        stratify=y,
    )

    print("Entrenamiento:", len(X_train))
    print("Prueba:", len(X_test))

    resultados = []
    modelos = {}
    predicciones_por_modelo = {}

    for nombre, parametros in CONFIGURACIONES.items():
        print(f"\nENTRENANDO MODELO '{nombre}': {parametros}")

        modelo = _crear_modelo(parametros)
        modelo.fit(X_train, y_train)

        predicciones = modelo.predict(X_test)
        probabilidades = modelo.predict_proba(X_test)[:, 1]

        resultados.append({
            "modelo": nombre,
            "accuracy": accuracy_score(y_test, predicciones),
            "precision": precision_score(y_test, predicciones, zero_division=0),
            "recall": recall_score(y_test, predicciones, zero_division=0),
            "f1": f1_score(y_test, predicciones, zero_division=0),
            "roc_auc": roc_auc_score(y_test, probabilidades),
        })

        modelos[nombre] = modelo
        predicciones_por_modelo[nombre] = predicciones

    comparacion = pd.DataFrame(resultados).set_index("modelo")

    print("\nCOMPARACION DE MODELOS:")
    print(comparacion.round(4))

    comparacion.to_csv("resultados/comparacion_random_forest.csv")

    mejor = comparacion["f1"].idxmax()
    modelo_rf = modelos[mejor]
    predicciones = predicciones_por_modelo[mejor]

    print(f"\nMEJOR MODELO (por F1-score): {mejor}")

    print("\nREPORTE:")
    print(classification_report(y_test, predicciones, zero_division=0))

    # Matriz de confusion.
    matriz = confusion_matrix(y_test, predicciones, labels=[0, 1])

    print("\nMATRIZ DE CONFUSION:")
    print(matriz)

    plt.figure(figsize=(7, 5))
    plt.imshow(matriz, cmap="Blues")
    plt.title(f"Matriz de confusion ({mejor})")
    plt.xlabel("Prediccion")
    plt.ylabel("Valor real")
    plt.xticks([0, 1], ["A tiempo", "Retrasado"])
    plt.yticks([0, 1], ["A tiempo", "Retrasado"])

    for i in range(2):
        for j in range(2):
            plt.text(j, i, matriz[i, j], ha="center", va="center")

    plt.tight_layout()
    plt.savefig("resultados/matriz_confusion.png")
    plt.close()

    # Importancia de variables.
    importancias = pd.DataFrame({
        "variable": variables,
        "importancia": modelo_rf.feature_importances_,
    }).sort_values("importancia", ascending=False)

    print("\nIMPORTANCIA DE VARIABLES:")
    print(importancias)

    importancias.to_csv("resultados/importancia_variables.csv", index=False)

    joblib.dump(modelo_rf, "modelos/random_forest.joblib")

    return modelo_rf
