import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# --- Carrega a base tratada ---
df = pd.read_csv('data/processed/obesity_tratado.csv')

print("Shape:", df.shape)
print("Colunas:", list(df.columns))
print()

# --- Separar X (features) e y (alvo) ---
X = df.drop(columns=['Obesity'])
y = df['Obesity']

print("Features (X):", X.shape)
print("Alvo (y):", y.shape)
print()
print("Classes do alvo:")
print(y.value_counts())

# --- Separação treino/teste ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Tamanho do treino:", X_train.shape)
print("Tamanho do teste:", X_test.shape)
print()
print("Distribuição do alvo no treino:")
print(y_train.value_counts())
print()
print("Distribuição do alvo no teste:")
print(y_test.value_counts())

# --- Definir colunas numéricas para escalonamento ---
colunas_numericas = ['Age', 'Height', 'Weight', 'FCVC', 'NCP',
                     'CH2O', 'FAF', 'TUE', 'IMC', 'IMC_categoria']

# --- Codificar o alvo (y) em números ---
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc = le.transform(y_test)

print("Classes codificadas:")
for i, classe in enumerate(le.classes_):
    print(f"  {i} → {classe}")
print()

# --- Construir o Pipeline ---
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('modelo', RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

# --- Treinar ---
print("Treinando o modelo...")
pipeline.fit(X_train, y_train_enc)
print("Treinamento concluído!")

# --- Experimento: remover Weight, Height, IMC e IMC_categoria ---
colunas_remover = ['Weight', 'Height', 'IMC', 'IMC_categoria']

X_train_hab = X_train.drop(columns=colunas_remover)
X_test_hab = X_test.drop(columns=colunas_remover)

pipeline_hab = Pipeline([
    ('scaler', StandardScaler()),
    ('modelo', RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

pipeline_hab.fit(X_train_hab, y_train_enc)
y_pred_hab = pipeline_hab.predict(X_test_hab)

print("=== ACURÁCIA SEM VARIÁVEIS FÍSICAS ===")
print(f"{accuracy_score(y_test_enc, y_pred_hab):.2%}")
print()
print(classification_report(
    y_test_enc,
    y_pred_hab,
    target_names=le.classes_
))

# --- Avaliação ---
y_pred = pipeline.predict(X_test)

print("=== ACURÁCIA ===")
print(f"{accuracy_score(y_test_enc, y_pred):.2%}")
print()

print("=== RELATÓRIO COMPLETO ===")
print(classification_report(
    y_test_enc,
    y_pred,
    target_names=le.classes_
))

# --- Matriz de Confusão ---
cm = confusion_matrix(y_test_enc, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=le.classes_,
    yticklabels=le.classes_
)
plt.title('Matriz de Confusão — Random Forest')
plt.ylabel('Classe Real')
plt.xlabel('Classe Prevista')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('assets/graficos/matriz_confusao.png', dpi=150, bbox_inches='tight')
plt.show()

from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score

# --- Modelo XGBoost ---
pipeline_xgb = Pipeline([
    ('scaler', StandardScaler()),
    ('modelo', XGBClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        eval_metric='mlogloss',
        verbosity=0
    ))
])

pipeline_xgb.fit(X_train_hab, y_train_enc)
y_pred_xgb = pipeline_xgb.predict(X_test_hab)

print("=== ACURÁCIA XGBoost (sem variáveis físicas) ===")
print(f"{accuracy_score(y_test_enc, y_pred_xgb):.2%}")
print()
print(classification_report(
    y_test_enc,
    y_pred_xgb,
    target_names=le.classes_
))

# --- Cross Validation nos dois modelos ---
print("=== CROSS VALIDATION (5 folds) ===")

cv_rf = cross_val_score(
    pipeline_hab, X_train_hab, y_train_enc,
    cv=5, scoring='accuracy'
)

cv_xgb = cross_val_score(
    pipeline_xgb, X_train_hab, y_train_enc,
    cv=5, scoring='accuracy'
)

print(f"Random Forest — média: {cv_rf.mean():.2%}, desvio: {cv_rf.std():.2%}")
print(f"XGBoost       — média: {cv_xgb.mean():.2%}, desvio: {cv_xgb.std():.2%}")

import joblib
import os

# --- Salvar o modelo final ---
os.makedirs('models', exist_ok=True)

joblib.dump(pipeline_xgb, 'models/modelo_final.pkl')
joblib.dump(le, 'models/label_encoder.pkl')

colunas_hab = list(X_train_hab.columns)
joblib.dump(colunas_hab, 'models/colunas_modelo.pkl')

print("Modelo salvo em models/modelo_final.pkl")
print("Label encoder salvo em models/label_encoder.pkl")
print("Colunas salvas em models/colunas_modelo.pkl")

# --- Importância das variáveis ---
modelo_xgb = pipeline_xgb.named_steps['modelo']

importancias = pd.Series(
    modelo_xgb.feature_importances_,
    index=X_train_hab.columns
).sort_values(ascending=False)

plt.figure(figsize=(12, 8))
sns.barplot(x=importancias.values, y=importancias.index, color='steelblue')
plt.title('Importância das variáveis — XGBoost')
plt.xlabel('Importância')
plt.ylabel('Variável')
plt.tight_layout()
plt.savefig('assets/graficos/importancia_variaveis.png', dpi=150, bbox_inches='tight')
plt.show()

print("Top 5 variáveis mais importantes:")
print(importancias.head())