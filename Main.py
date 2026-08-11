# %%
'''IMPORTANDO BANCO DE DADOS'''


import pandas as pd

url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"

df = pd.read_csv(url)

df.head()

###################
# %%
'''PROBLEMA de CLASSIFICAÇÃO DESBALANCEADA'''

df["Class"].value_counts(normalize=True)

###################


# %%
'''FEATURE ENGINEERING: Criar variáveis que ajudam 
o modelo a aprender melhor."Empurãozinho". '''

# Essa função aplica função logaítimica na coluna Amount
# Reduz a diferença e mantén a distribuição mais equilibrada

import numpy as np

df["Amount_log"] = np.log1p(df["Amount"])

# Padronização de Dados

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

df["Amount_Scaled"] = scaler.fit_transform(df[["Amount"]])

# Preparando Dados para preparar o modelo

from sklearn.model_selection import train_test_split

x = df.drop("Class", axis=1)
y = df["Class"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, stratify=y, test_size=0.3, random_state=42
)



# %%
'''LOGISTIC REGRESSION'''
#Modelo de Classificação. Utilizado para prever categorias
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)

model.fit(x_train, y_train)

y_pred = model.predict(x_test)



# %%
#Print resultado

from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))



# %%
'''CURVA ROC: Métrica mostra o desempenho do modelo
 em diferentes lineares de decisão'''

from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

y_probs = model.predict_proba(x_test)[:,1]
fpr, tpr, _ = roc_curve(y_test, y_probs)

plt.plot(fpr, tpr)
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.show()

print("AUC: ", roc_auc_score(y_test, y_probs))



# %%
'''
PRECISION-RECALL Curve: Mostra o equilibrio entre duas métricas 
'''
from sklearn.metrics import precision_recall_curve

precision, recall, _ = precision_recall_curve(y_test, y_probs)

plt.plot(recall, precision)
plt.title("Preciosion-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.show()



# %%
'''
BALANCEAMENTO DE DADOS
'''
#Undersampling
fraudes = df[df["Class"] == 1]
normais = df[df["Class"] == 0].sample(len(fraudes), random_state=42)

df_under = pd.concat([fraudes, normais])

#Oversampling
from imblearn.over_sampling import SMOTE

smote = SMOTE()

x_res, y_res = smote.fit_resample(x, y)




# %%
'''RANDOM FOREST: CONJUNTO DE VARIAS ÁRVORE DE DECISÃO'''
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(
    n_estimators=50,
    max_depth=10,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42
)

rf.fit(x_train, y_train)

y_pred_rf = rf.predict(x_test)

print(classification_report(y_test, y_pred_rf))



# %%
'''ORGANIZA FLUXO DE PROCESSAMENTO'''
from sklearn.pipeline import Pipeline

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

pipeline.fit(x_train, y_train)

y_pred = pipeline.predict(x_test)



# %%
'''PROBABILIDADE DE FRAUDE AJUSTADA PARA 0,3'''
threshold = 0.3

y_pred_custom = (y_probs > threshold).astype(int)

print(classification_report(y_test, y_pred_custom))




# %%
from xgboost import XGBClassifier

xgb = XGBClassifier(
    scale_pos_wheight=10, #ajuda com desbalanceamento
    use_label_encoder=False,
    eval_metric="logloss"
)

xgb.fit(x_train, y_train)

y_pred_xgb = xgb.predict(x_test)


# %%

print(classification_report(y_test, y_pred_xgb))



# %% 
'''IDENTIFICA VARIÁVEIS MAIS IMPORTANTES'''
import matplotlib.pyplot as plt
importancias = xgb.feature_importances_

plt.bar(range(len(importancias)), importancias)
plt.title("Importância das variáveis")
plt.show()


# %%

'''AJUSTE DE HIPERPARAMETROS'''

from sklearn.model_selection import GridSearchCV

param_grid = {
    "max_depth": [3, 5],
    "n_estimators": [50, 100]
}

grid = GridSearchCV(
    XGBClassifier(eval_metric="logloss"),
    param_grid,
    scoring="recall",
    cv=3
)

grid.fit(x_train, y_train)

print("MELHOR MODELO: ", grid.best_params_)





#%%

'''EXPLICABILIDADE (SHAP)'''
import shap
explainer = shap.Explainer(xgb)
shap_values = explainer(x_test[:100])

shap.plots.bar(shap_values)


# %%
