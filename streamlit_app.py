import streamlit as st
import pandas as pd
import numpy as np
from joblib import load
import matplotlib.pyplot as plt

# =========================================
# 1. Cargar modelo, scaler y datos
# =========================================
@st.cache_resource
def load_model_and_scaler():
    model = load("models/random_forest_final.pkl")
    scaler = load("models/scaler.pkl")
    return model, scaler

@st.cache_data
def load_data():
    df = pd.read_csv("data/clean/heart_disease_clean.csv")
    return df

model, scaler = load_model_and_scaler()
df = load_data()

FEATURE_COLUMNS = [
    "edad",
    "sexo",
    "tipo_dolor_pecho",
    "tension_reposo",
    "colesterol",
    "azucar_ayunas_alta",
    "ecg_reposo",
    "frecuencia_maxima",
    "angina_ejercicio",
    "depresion_st",
    "pendiente_st",
    "vasos_principales",
    "talasemia_tipo",
]

NUM_COLS = ["edad", "tension_reposo", "colesterol", "frecuencia_maxima", "depresion_st"]

# =========================================
# 2. Sidebar = índice de diapositivas
# =========================================
st.sidebar.title("Índice")
page = st.sidebar.radio(
    "Secciones:",
    [
        "01 - Introducción",
        "02 - Dataset y EDA",
        "03 - Variables y glosario clínico",
        "04 - Modelos y métricas",
        "05 - Importancia de variables",
        "06 - Predicción interactiva",
        "07 - Conclusiones",
        "08 - Futuras mejoras",
    ],
)

st.sidebar.markdown("---")
st.sidebar.caption("Proyecto ML – Heart Disease (Cleveland)")

# =========================================
# 3. DIAPOSITIVA 1 – INTRODUCCIÓN
# =========================================
if page == "01 - Introducción":
    st.title("🫀 Predicción de Enfermedad Cardíaca")
    st.subheader("Proyecto de Machine Learning – Cleveland Heart Disease")

    st.markdown(
        """
### ¿Qué problema queremos resolver?

Predecir si un paciente presenta **enfermedad cardiaca** a partir de variables clínicas:

- Datos simples: edad, presión, colesterol...
- Datos de pruebas: ECG, respuesta al ejercicio, etc.

Convertimos el problema en **clasificación binaria**:

- `0` → paciente **sano**  
- `1` → paciente con **enfermedad cardiaca** (leve, moderada o grave)
"""
    )
    st.markdown(
        """
### Target del modelo

Para entrenar el algoritmo usamos la columna **`enfermedad_cardiaca`** como variable objetivo.

Esta variable se construyó a partir del `target_original` del dataset UCI:

- `0` → paciente **sano**
- `1` → paciente con **enfermedad cardiaca** (incluye grados leves a graves)

El dataset original tenía valores 0–4, donde 1, 2, 3 y 4 representan distintos grados de enfermedad.
Para simplificar el problema, lo convertimos en una **clasificación binaria**:


- 0 = sano
- 1 = enfermo

Así el modelo aprende a distinguir si un paciente presenta **enfermedad cardiaca**.
"""
    )

    st.markdown(
        """
    
### Pipeline del proyecto

1. Carga, limpieza y preparación de datos (Notebook 01)  
2. EDA y entendimiento de variables  
3. División Train/Test y escalado de numéricas  
4. Modelos básicos (Regresión Logística, Random Forest…) – Notebook 02  
5. Modelos avanzados y tuning (GridSearchCV) – Notebook 03  
6. Selección de modelo final + importancia de variables  
7. App interactiva con Streamlit 
"""
    )

# =========================================
# 4. DIAPOSITIVA 2 – DATASET Y EDA
# =========================================
elif page == "02 - Dataset y EDA":
    st.title(" Dataset y EDA")

    st.markdown(
        """
### Origen del dataset

- Fuente: **UCI Machine Learning Repository – Heart Disease**
- Subconjunto utilizado: **Cleveland**

Tras limpiar nulos tenemos:
"""
    )

    st.write(f"- Filas (pacientes): **{df.shape[0]}**")
    st.write(f"- Columnas (variables): **{df.shape[1]}**")

    st.markdown(
        """
El **Análisis Exploratorio de Datos (EDA)** sirve para:
- Ver distribuciones de variables.
- Detectar outliers o errores raros.
- Entender relaciones básicas antes de entrenar modelos.

En medicina, esto es clave para comprobar que los datos **tienen sentido clínico**.
"""
    )

    # Distribución objetivo
    st.markdown("### Distribución de la variable objetivo (`enfermedad_cardiaca`)")

    fig, ax = plt.subplots()
    df["enfermedad_cardiaca"].value_counts().sort_index().plot(kind="bar", ax=ax)
    ax.set_xticklabels(["Sano (0)", "Enfermo (1)"], rotation=0)
    ax.set_ylabel("Número de pacientes")
    st.pyplot(fig)

    st.markdown(
        """
La distribución está relativamente **equilibrada** entre sanos y enfermos, así que
no necesitamos técnicas especiales para desbalanceo.
"""
    )

    st.markdown("### Distribución de algunas variables numéricas")

    cols_num = ["edad", "colesterol", "frecuencia_maxima"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))

    for col, ax in zip(cols_num, axes):
        ax.hist(df[col], bins=10, edgecolor="black")
        ax.set_title(col)

    plt.tight_layout()
    st.pyplot(fig)

    st.markdown(
        """
- **edad**: mayoría de pacientes entre 40 y 70 años.  
- **colesterol**: hay valores elevados (factor de riesgo clásico).  
- **frecuencia_maxima**: indica cómo responde el corazón al esfuerzo.
"""
    )

# =========================================
# 5. DIAPOSITIVA 3 – VARIABLES Y GLOSARIO
# =========================================
elif page == "03 - Variables y glosario clínico":
    st.title(" Variables del modelo y glosario clínico")

    st.markdown(
        """
### Variables (features) usadas por el modelo

| Columna              | Descripción breve |
|----------------------|-------------------|
| **edad**             | Edad del paciente (años) |
| **sexo**             | 1 = hombre, 0 = mujer |
| **tipo_dolor_pecho** | Tipo de dolor torácico (1–4) |
| **tension_reposo**   | Presión arterial en reposo (mm Hg) |
| **colesterol**       | Colesterol sérico (mg/dl) |
| **azucar_ayunas_alta** | 1 si glucosa en ayunas > 120 mg/dl |
| **ecg_reposo**       | Resultado del ECG en reposo |
| **frecuencia_maxima**| Frecuencia cardiaca máxima alcanzada |
| **angina_ejercicio** | 1 si presenta angina inducida por ejercicio |
| **depresion_st**     | Descenso del segmento ST tras el ejercicio |
| **pendiente_st**     | Pendiente del segmento ST en el ECG |
| **vasos_principales**| Nº de vasos principales coloreados por fluoroscopia |
| **talasemia_tipo**   | Resultado de prueba nuclear cardiaca (normal / defectos) |
"""
    )

    st.markdown("### Glosario clínico")

    with st.expander("¿Qué es el segmento ST y la depresión ST?"):
        st.markdown(
            """
El **segmento ST** es una parte del electrocardiograma.

Cuando el ST **baja** durante el esfuerzo (depresión ST), suele indicar
**isquemia**, es decir, falta de riego sanguíneo al corazón.

Por eso la variable **depresion_st** es tan importante en el modelo.
"""
        )

    with st.expander("¿Qué es la pendiente ST (pendiente_st)?"):
        st.markdown(
            """
La **pendiente ST** describe la forma del segmento ST en el ECG de esfuerzo:

- 1 → ascendente  
- 2 → plana  
- 3 → descendente  

Pendientes planas o descendentes suelen asociarse a **isquemia**.
"""
        )

    with st.expander("¿Qué mide talasemia_tipo (thal)?"):
        st.markdown(
            """
En este dataset, **thal** representa el resultado de una **prueba nuclear cardiaca**:

- 3 → normal  
- 6 → defecto fijo (posible infarto antiguo)  
- 7 → defecto reversible (isquemia inducible)

Por eso esta variable aparece como una de las más importantes en el modelo.
"""
        )

    with st.expander("¿Qué son los vasos_principales (ca)?"):
        st.markdown(
            """
Número de **vasos coronarios principales** coloreados por fluoroscopia (0 a 3).

Cuantos más vasos afectados, mayor probabilidad de enfermedad coronaria significativa.
"""
        )

# =========================================
# 6. DIAPOSITIVA 4 – MODELOS Y MÉTRICAS
# =========================================
elif page == "04 - Modelos y métricas":
    st.title("Modelos probados y métricas")

    st.markdown(
        """
### Modelos utilizados

1. **Regresión Logística (baseline real)**  
   - Modelo lineal, interpretable.
   - Sirve como punto de comparación inicial.

2. **Random Forest (básico) – *Modelo final***  
   - Mejor equilibrio entre Accuracy, Recall y F1.
   - Recall en test: **0.82**.

3. **Random Forest con GridSearchCV (tuning)**  
   - Aumentó la precisión, pero **redujo el recall de 0.82 → 0.71** (bajando 11 puntos).
   - En salud, perder capacidad para detectar enfermos es crítico.
   - Por eso fue descartado como modelo final.
"""
    )

    st.markdown("### Métricas clave en el conjunto de test")

    data_metricas = pd.DataFrame(
        {
            "Modelo": ["Logistic Regression", "Random Forest"],
            "Accuracy": [0.833, 0.867],
            "Precision": [0.846, 0.885],
            "Recall": [0.786, 0.821],
            "F1": [0.815, 0.852],
        }
    )

    st.dataframe(data_metricas, use_container_width=True)

    st.markdown("### ¿Qué significa cada métrica?")

    st.markdown(
        """
- **Accuracy**: porcentaje total de aciertos.  
- **Precision (clase 1)**: de todos los que el modelo marca como enfermos,
  ¿cuántos lo son de verdad?  
- **Recall (sensibilidad)**: de todos los enfermos reales, ¿a cuántos detectamos?  
- **F1**: media armónica entre precision y recall (resumen del equilibrio entre ambas).
"""
    )

    st.markdown("### Comparación visual")

    fig, ax = plt.subplots(figsize=(8, 5))

    x = np.arange(len(data_metricas["Modelo"]))
    width = 0.25

    ax.bar(x - width, data_metricas["Accuracy"], width, label="Accuracy")
    ax.bar(x, data_metricas["F1"], width, label="F1")
    ax.bar(x + width, data_metricas["Recall"], width, label="Recall")

    ax.set_xticks(x)
    ax.set_xticklabels(data_metricas["Modelo"], rotation=15)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Valor de la métrica")
    ax.legend()

    st.pyplot(fig)

    st.markdown(
        """
### Decisión de modelo final

El **Random Forest básico** ofreció:

- Mejor **F1** y mejor **recall** que la Regresión Logística.  
- Un comportamiento más equilibrado que el Random Forest ajustado
  (el tuning aumentó la precisión pero bajó demasiado el recall).

En un contexto de salud, es más peligroso **no detectar enfermos** que dar
algún falso positivo.  
Por eso elegimos como **modelo final** el **Random Forest sin tuning**.
"""
    )

# =========================================
# 7. DIAPOSITIVA 5 – IMPORTANCIA DE VARIABLES
# =========================================
elif page == "05 - Importancia de variables":
    st.title(" Importancia de variables (Random Forest final)")

    st.markdown(
        """
El modelo Random Forest permite estimar la **importancia de cada variable**.

Cuanto mayor la importancia, más contribuye esa variable a las decisiones
de los árboles del bosque.
"""
    )

    importances = model.feature_importances_ * 100
    feat_imp = (
        pd.DataFrame({"feature": FEATURE_COLUMNS, "importance (%)": importances})
        .sort_values("importance (%)", ascending=False)
        .reset_index(drop=True)
    )
    feat_imp["importance (%)"] = feat_imp["importance (%)"].round(1)

    st.markdown("### Top 10 variables más importantes")
    st.dataframe(feat_imp.head(10), use_container_width=True)

    st.bar_chart(feat_imp.set_index("feature")["importance (%)"].head(10))

    st.markdown(
        """
Se observa que destacan:

- **tipo_dolor_pecho**  
- **talasemia_tipo**  
- **frecuencia_maxima**  
- **depresion_st**  
- **vasos_principales**

Todas ellas tienen una relación clínica razonable con el riesgo
de enfermedad cardiaca.
"""
    )

# =========================================
# 8. DIAPOSITIVA 6 – PREDICCIÓN INTERACTIVA
# =========================================
elif page == "06 - Predicción interactiva":
    st.title(" Predicción individual de riesgo")

    st.markdown(
        """
Introduce los datos de un paciente para obtener la predicción del modelo.

- **Salida:**  
  - `0` → sin enfermedad cardiaca significativa  
  - `1` → presencia de enfermedad cardiaca
"""
    )

    col1, col2 = st.columns(2)

    with col1:
        edad = st.number_input("Edad", min_value=18, max_value=100, value=50, step=1)

        sexo_str = st.selectbox("Sexo", ["Hombre", "Mujer"])
        sexo = 1 if sexo_str == "Hombre" else 0

        tipo_dolor_pecho_str = st.selectbox(
            "Tipo de dolor de pecho (cp)",
            [
                "1 - Angina típica",
                "2 - Angina atípica",
                "3 - Dolor no anginoso",
                "4 - Asintomático",
            ],
        )
        tipo_dolor_pecho = int(tipo_dolor_pecho_str.split(" ")[0])

        tension_reposo = st.number_input(
            "Presión arterial en reposo (trestbps)",
            min_value=70,
            max_value=250,
            value=130,
            step=1,
        )

        colesterol = st.number_input(
            "Colesterol sérico (chol)",
            min_value=100,
            max_value=600,
            value=240,
            step=1,
        )

        azucar_ayunas_str = st.selectbox(
            "Azúcar en ayunas > 120 mg/dl (fbs)", ["No", "Sí"]
        )
        azucar_ayunas_alta = 1 if azucar_ayunas_str == "Sí" else 0

    with col2:
        ecg_reposo_str = st.selectbox(
            "ECG en reposo (restecg)",
            [
                "0 - Normal",
                "1 - Anormalidad ST-T",
                "2 - Hipertrofia ventricular probable/definida",
            ],
        )
        ecg_reposo = int(ecg_reposo_str.split(" ")[0])

        frecuencia_maxima = st.number_input(
            "Frecuencia cardiaca máxima (thalach)",
            min_value=60,
            max_value=250,
            value=150,
            step=1,
        )

        angina_ejercicio_str = st.selectbox(
            "Angina inducida por ejercicio (exang)", ["No", "Sí"]
        )
        angina_ejercicio = 1 if angina_ejercicio_str == "Sí" else 0

        depresion_st = st.number_input(
            "Depresión ST inducida por esfuerzo (oldpeak)",
            min_value=-2.0,
            max_value=10.0,
            value=1.0,
            step=0.1,
        )

        pendiente_st_str = st.selectbox(
            "Pendiente del segmento ST (slope)",
            ["1 - Ascendente", "2 - Plana", "3 - Descendente"],
        )
        pendiente_st = int(pendiente_st_str.split(" ")[0])

        vasos_principales = st.number_input(
            "Nº de vasos principales coloreados (ca)",
            min_value=0,
            max_value=3,
            value=0,
            step=1,
        )

        talasemia_tipo_str = st.selectbox(
            "Talasemia (thal)",
            ["3 - Normal", "6 - Defecto fijo", "7 - Defecto reversible"],
        )
        talasemia_tipo = int(talasemia_tipo_str.split(" ")[0])

    input_data = pd.DataFrame(
        [
            {
                "edad": edad,
                "sexo": sexo,
                "tipo_dolor_pecho": tipo_dolor_pecho,
                "tension_reposo": tension_reposo,
                "colesterol": colesterol,
                "azucar_ayunas_alta": azucar_ayunas_alta,
                "ecg_reposo": ecg_reposo,
                "frecuencia_maxima": frecuencia_maxima,
                "angina_ejercicio": angina_ejercicio,
                "depresion_st": depresion_st,
                "pendiente_st": pendiente_st,
                "vasos_principales": vasos_principales,
                "talasemia_tipo": talasemia_tipo,
            }
        ]
    )

    st.markdown("### Datos introducidos")
    st.dataframe(input_data)

    if st.button("🔍 Predecir riesgo"):
        X_input = input_data.copy()
        X_input[NUM_COLS] = scaler.transform(X_input[NUM_COLS])
        X_input = X_input[FEATURE_COLUMNS]

        pred = model.predict(X_input)[0]
        proba = model.predict_proba(X_input)[0][1]
        proba_pct = proba * 100

        st.subheader("Resultado de la predicción")
        if pred == 1:
            st.error(
                f"El modelo predice **ENFERMEDAD CARDÍACA (clase 1)**.\n"
                f"Probabilidad estimada de enfermedad: **{proba_pct:.1f}%**"
            )
        else:
            st.success(
                f"El modelo predice **SIN enfermedad cardiaca significativa (clase 0)**.\n"
                f"Probabilidad estimada de enfermedad: **{proba_pct:.1f}%**"
            )

        st.caption("⚠️ Modelo orientativo. No sustituye valoración médica real.")

# =========================================
# 9. DIAPOSITIVA 7 – CONCLUSIONES
# =========================================
elif page == "07 - Conclusiones":
    st.title(" Conclusiones del proyecto")

    st.markdown(
        """
### Conclusiones principales

- Dataset **limpio y equilibrado** → válido para un modelo de clasificación binaria.  
- Las variables más importantes (**dolor de pecho, talasemia, ST, frecuencia máxima, vasos coronarios**)  
  tienen **coherencia clínica**, el modelo no está aprendiendo ruido.
- El **Random Forest básico** obtiene el mejor equilibrio entre **Accuracy, Recall y F1**,  
  mejorando a la **Regresión Logística**.
- El Random Forest con tuning aumenta la precisión pero **pierde recall y F1**,  
  por lo que resulta demasiado conservador en un contexto clínico.
"""
    )

# =========================================
# 10. DIAPOSITIVA 8 – FUTURAS MEJORAS
# =========================================
elif page == "08 - Futuras mejoras":
    st.title(" Futuras mejoras")

    st.markdown(
        """
### 1. Ampliar el dataset
Incorporar más pacientes y más centros de origen para mejorar la robustez del modelo.

---

### 2. Probar modelos adicionales
Explorar alternativas como Gradient Boosting o modelos similares para comparar rendimiento.

---

### 3. Mejorar explicaciones
Añadir visualizaciones sencillas o explicaciones más claras de por qué el modelo predice riesgo alto o bajo.

---

### 4. Mejorar la app
Publicar la app online y añadir opciones como guardar informes o historial de predicciones.


"""
    )
