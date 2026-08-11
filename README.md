# Detecção de Fraude em Cartões de Crédito

Este repositório contém um pipeline completo em Python para análise, modelagem e interpretação de dados de transações financeiras. O objetivo principal é identificar transações fraudulentas utilizando técnicas avançadas de machine learning para lidar com dados altamente desbalanceados.

## 🎯 Objetivo do Projeto

Fraudes bancárias representam uma fração minúscula do total de transações, o que cria um grande desafio de classificação desbalanceada. Este projeto implementa e compara diferentes estratégias (Engenharia de Recursos, Undersampling, SMOTE, Pipelines) e algoritmos de classificação para maximizar a detecção de fraudes (Recall) sem gerar um volume excessivo de falsos positivos.

## 🛠️ Stack Tecnológica

O projeto foi desenvolvido em Python e utiliza as seguintes bibliotecas principais:

* **Manipulação de Dados:** `pandas`, `numpy`
* **Machine Learning & Avaliação:** `scikit-learn`
* **Tratamento de Desbalanceamento:** `imbalanced-learn` (SMOTE)
* **Modelos de Gradiente Boosting:** `xgboost`
* **Visualização de Dados:** `matplotlib`
* **Explicabilidade do Modelo:** `shap`

## 🚀 Fluxo de Desenvolvimento

O script está organizado em blocos interativos (`# %%`) e executa as seguintes etapas:

* **Importação de Dados:** Consumo direto do dataset de cartões de crédito hospedado no Google Cloud (TensorFlow Data).
* **Análise de Desbalanceamento:** Verificação da proporção da variável alvo `Class`.
* **Engenharia de Recursos (Feature Engineering):**
  * Aplicação de transformação logarítmica (`log1p`) para normalizar a distribuição do valor da transação (`Amount`).
  * Padronização de escala com `StandardScaler`.
* **Treinamento de Modelos Base:**
  * Regressão Logística (`LogisticRegression`)
  * Floresta Aleatória (`RandomForestClassifier`)
* **Avaliação de Métricas:**
  * Geração de relatórios de classificação (`classification_report`).
  * Plotagem e cálculo da Curva ROC / AUC.
  * Plotagem da curva Precision-Recall.
* **Técnicas de Balanceamento:**
  * Undersampling manual da classe majoritária.
  * Oversampling sintético via SMOTE.
* **Otimização e Robustez:**
  * Construção de Pipeline para evitar vazamento de dados (*data leakage*).
  * Ajuste fino do limiar de decisão de probabilidade (Threshold customizado para 0.3).
  * Treinamento do classificador XGBoost.
* **Tuning de Hiperparâmetros:** Busca automatizada com `GridSearchCV` focando na otimização da métrica de Recall.
* **Análise de Importância e SHAP:**
  * Gráfico de barras nativo das variáveis mais importantes do XGBoost.
  * Uso da biblioteca SHAP para explicar o impacto individual de cada variável nas previsões do modelo.
