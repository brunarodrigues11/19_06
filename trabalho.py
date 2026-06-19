import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    cross_val_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Modelos
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

# Métricas
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# =====================================================
# CARREGAR DATASET
# =====================================================
df = pd.read_csv("classificação_de_gênero.csv")

print("Primeiras linhas do dataset:")
print(df.head())

# =====================================================
# SEPARAÇÃO DAS VARIÁVEIS
# =====================================================
X = df.drop("gender", axis=1)
y = df["gender"]

# =====================================================
# DIVISÃO TREINO E TESTE
# =====================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Dados normalizados (necessários para alguns modelos)
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =====================================================
# EXERCÍCIO 1 - REGRESSÃO LOGÍSTICA
# =====================================================
print("\n" + "="*50)
print("EXERCÍCIO 1 - REGRESSÃO LOGÍSTICA")
print("="*50)

modelo_log = LogisticRegression(random_state=42)
modelo_log.fit(X_train_scaled, y_train)

y_pred_log = modelo_log.predict(X_test_scaled)

acc = accuracy_score(y_test, y_pred_log)
prec = precision_score(y_test, y_pred_log, pos_label="Male")
rec = recall_score(y_test, y_pred_log, pos_label="Male")
f1 = f1_score(y_test, y_pred_log, pos_label="Male")

print(f"Acurácia : {acc:.4f}")
print(f"Precisão : {prec:.4f}")
print(f"Recall    : {rec:.4f}")
print(f"F1-Score  : {f1:.4f}")

print("\nRelatório de Classificação:")
print(classification_report(y_test, y_pred_log))

# Coeficientes
coeficientes = pd.DataFrame({
    "Feature": X.columns,
    "Coeficiente": modelo_log.coef_[0]
})

coeficientes["Importância"] = (
    coeficientes["Coeficiente"].abs()
)

coeficientes = coeficientes.sort_values(
    by="Importância",
    ascending=False
)

print("\nFeatures mais importantes:")
print(coeficientes[["Feature", "Coeficiente"]])

# =====================================================
# EXERCÍCIO 2 - COMPARAÇÃO DOS MODELOS
# =====================================================
print("\n" + "="*50)
print("EXERCÍCIO 2 - COMPARAÇÃO DOS MODELOS")
print("="*50)

modelos = {
    "Logistic Regression":
        LogisticRegression(random_state=42),

    "Decision Tree":
        DecisionTreeClassifier(random_state=42),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
}

resultados = []

for nome, modelo in modelos.items():

    # Regressão Logística usa dados normalizados
    if nome == "Logistic Regression":
        modelo.fit(X_train_scaled, y_train)
        y_pred = modelo.predict(X_test_scaled)

    # Árvores não precisam de normalização
    else:
        modelo.fit(X_train, y_train)
        y_pred = modelo.predict(X_test)

    f1 = f1_score(
        y_test,
        y_pred,
        pos_label="Male"
    )

    resultados.append([nome, f1])

resultado_df = pd.DataFrame(
    resultados,
    columns=["Modelo", "F1-Score"]
)

resultado_df = resultado_df.sort_values(
    by="F1-Score",
    ascending=False
)

print(resultado_df)

melhor_modelo = resultado_df.iloc[0]["Modelo"]

print(f"\nMelhor modelo: {melhor_modelo}")

# =====================================================
# EXERCÍCIO 3 - OVERFITTING NA ÁRVORE
# =====================================================
print("\n" + "="*50)
print("EXERCÍCIO 3 - OVERFITTING")
print("="*50)

profundidades = range(1, 16)

acc_train = []
acc_test = []

for d in profundidades:

    arvore = DecisionTreeClassifier(
        max_depth=d,
        random_state=42
    )

    arvore.fit(X_train, y_train)

    pred_train = arvore.predict(X_train)
    pred_test = arvore.predict(X_test)

    acc_train.append(
        accuracy_score(y_train, pred_train)
    )

    acc_test.append(
        accuracy_score(y_test, pred_test)
    )

plt.figure(figsize=(10, 6))

plt.plot(
    profundidades,
    acc_train,
    marker="o",
    label="Treino"
)

plt.plot(
    profundidades,
    acc_test,
    marker="o",
    label="Teste"
)

plt.xlabel("max_depth")
plt.ylabel("Acurácia")
plt.title("Overfitting na Árvore de Decisão")
plt.xticks(profundidades)
plt.legend()
plt.grid(True)
plt.show()

# =====================================================
# EXERCÍCIO 4 - PIPELINE COM KNN
# =====================================================
print("\n" + "="*50)
print("EXERCÍCIO 4 - PIPELINE COM KNN")
print("="*50)

scores = []

for k in range(1, 21):

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(
            n_neighbors=k
        ))
    ])

    cv_scores = cross_val_score(
        pipeline,
        X,
        y,
        cv=5,
        scoring="f1_macro"
    )

    scores.append(cv_scores.mean())

resultado_knn = pd.DataFrame({
    "K": range(1, 21),
    "F1 Médio": scores
})

print(resultado_knn)

melhor_k = resultado_knn.loc[
    resultado_knn["F1 Médio"].idxmax(),
    "K"
]

melhor_f1 = resultado_knn["F1 Médio"].max()

print(f"\nMelhor K: {melhor_k}")
print(f"Melhor F1 Médio: {melhor_f1:.4f}")

# Gráfico do KNN
plt.figure(figsize=(10, 6))

plt.plot(
    range(1, 21),
    scores,
    marker="o"
)

plt.xlabel("Número de vizinhos (K)")
plt.ylabel("F1 Médio")
plt.title("Escolha do Melhor K")
plt.xticks(range(1, 21))
plt.grid(True)
plt.show()

# =====================================================
# EXERCÍCIO 5 - NAIVE BAYES
# =====================================================
from sklearn.naive_bayes import GaussianNB

print("\n" + "="*50)
print("EXERCÍCIO 5 - NAIVE BAYES")
print("="*50)

# O Naive Bayes não precisa de normalização
modelo_nb = GaussianNB()

# Treinamento
modelo_nb.fit(X_train, y_train)

# Previsões
y_pred_nb = modelo_nb.predict(X_test)

# Probabilidades de cada classe
probas = modelo_nb.predict_proba(X_test)

print("Primeiras 5 probabilidades:")
for i in range(min(5, len(probas))):
    print(f"\nAmostra {i+1}:")
    print(
        f"Female = {probas[i][0]:.4f} | "
        f"Male = {probas[i][1]:.4f}"
    )

# Métricas
acc_nb = accuracy_score(y_test, y_pred_nb)
prec_nb = precision_score(
    y_test,
    y_pred_nb,
    pos_label="Male"
)
rec_nb = recall_score(
    y_test,
    y_pred_nb,
    pos_label="Male"
)
f1_nb = f1_score(
    y_test,
    y_pred_nb,
    pos_label="Male"
)

print(f"\nAcurácia : {acc_nb:.4f}")
print(f"Precisão : {prec_nb:.4f}")
print(f"Recall    : {rec_nb:.4f}")
print(f"F1-Score  : {f1_nb:.4f}")

print("\nRelatório de Classificação:")
print(classification_report(
    y_test,
    y_pred_nb
))

# =====================================================
# RESUMO FINAL
# =====================================================
print("\n" + "="*50)
print("RESUMO FINAL")
print("="*50)

print(f"F1 Regressão Logística: {f1:.4f}")
print(f"F1 Naive Bayes: {f1_nb:.4f}")
print(f"Melhor Modelo Geral: {melhor_modelo}")
print(f"Melhor K do KNN: {melhor_k}")
print(f"Melhor F1 Médio do KNN: {melhor_f1:.4f}")