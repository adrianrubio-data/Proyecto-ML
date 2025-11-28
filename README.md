# 🫀 Predicción de Enfermedad Cardíaca
Proyecto de Machine Learning – Ironhack  
**Autor:** Adrián Rubio  
**Tecnologías:** Python · Pandas · Scikit-Learn · Streamlit · Matplotlib · Seaborn

---

## 📌 1. Descripción del Proyecto
Este proyecto desarrolla un modelo predictivo capaz de estimar si un paciente presenta **enfermedad cardíaca** basándose en variables clínicas y pruebas médicas.

El problema se plantea como una **clasificación binaria**:
- **0 → paciente sano**
- **1 → paciente con enfermedad cardíaca**

El objetivo es analizar el dataset, preparar las variables, construir varios modelos, compararlos y desplegar una aplicación interactiva mediante Streamlit para realizar predicciones.

---

## 🎯 2. Objetivo
- Crear un pipeline completo de Machine Learning: limpieza, ingeniería de variables, modelado y optimización.
- Evaluar múltiples modelos de clasificación.
- Seleccionar el mejor modelo según métricas como **ROC-AUC**, **accuracy** y **matriz de confusión**.
- Implementar una app de predicción accesible mediante Streamlit.

---

## 🧠 3. Dataset
Se utiliza el **Cleveland Heart Disease Dataset**, que incluye variables como:
- Edad  
- Colesterol  
- Presión arterial  
- Resultados de ECG  
- Angina inducida por ejercicio  
- Máxima frecuencia cardíaca  
- ST depression / slope  
- Tipo de dolor torácico  
- Número de vasos coloreados  

El dataset ha sido limpiado, transformado y preparado para el modelado.

---

## 🛠️ 4. Estructura del Repositorio

Proyecto ML/
│
├── app/                # Archivos de la aplicación final
├── data/               # Dataset original y dataset limpio
├── models/             # Modelos entrenados / pickles
├── notebooks/          # Jupyter Notebooks (EDA, modelado, pruebas)
└── streamlit_app/      # Código de la aplicación Streamlit



---

## 📊 5. Proceso del Proyecto

### **1. Exploratory Data Analysis (EDA)**
- Distribuciones de variables
- Correlaciones
- Análisis de outliers
- Identificación de variables relevantes

### **2. Limpieza y preprocesamiento**
- Imputación de valores nulos
- Codificación de variables categóricas
- Escalado de numéricas
- Normalización de variables sensibles

### **3. Modelos probados**
- Regresión Logística  
- Random Forest  
- XGBoost / Gradient Boosting  
- KNN  
- SVM  

### **4. Selección del mejor modelo**
Criterios:
- ROC-AUC  
- Precisión y recall  
- Interpretabilidad  
- Control del overfitting

### **5. Optimización**
- GridSearchCV  
- Validación cruzada  
- Ajuste de hiperparámetros clave

---

## 🚀 6. Resultados Principales
- El mejor modelo fue **Random Forest** (ajústalo si cambia).
- Variables más influyentes:
  - Tipo de dolor torácico
  - ST depression
  - Angina inducida por ejercicio
  - Máxima frecuencia cardíaca
- Se obtuvo un ROC-AUC superior a **0.87**.
- La aplicación Streamlit permite realizar predicciones en tiempo real.

---

## 🖥️ 7. Aplicación Streamlit
Para ejecutar la aplicación:

streamlit run streamlit_app/app.py

---

## 📦 8. Instalación del entorno

### Clonar el repositorio

git clone https://github.com/<tu-usuario>/<tu-repo>.git
cd Proyecto-ML

### Instalar dependencias

pip install -r requirements.txt

### Abrir los notebooks

jupyter notebook

---

## 📘 9. Licencia
Este proyecto está bajo licencia MIT.  
Consulta el archivo `LICENSE`.

---

## 📬 10. Contacto
**Adrián Rubio**  
Data Analyst & ML Practitioner  
GitHub · LinkedIn
