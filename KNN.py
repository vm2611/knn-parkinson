import sklearn
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score,f1_score, ConfusionMatrixDisplay
from sklearn.model_selection import RandomizedSearchCV, train_test_split,GridSearchCV,_search
import numpy as np
import pandas as pd 
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif
scaler = MinMaxScaler()

#  Carregar dataset
df = pd.read_csv('pd_speech_features.csv', header=1)

#  tirando id e classe
X = df.drop(columns=['id', 'class']).values 
y = df['class'].values 
n_features = df.drop(columns=['id', 'class']).shape[1]
#  Divisão entre  treino e  teste
n_pacientes=len(df)//3
#X = X.reshape((n_pacientes, 3, n_features))

X_per_patient=X.reshape((n_pacientes,3,n_features))
y_per_patient=y[::3]
X_train_3d, X_test_3d, y_train_1d, y_test_1d = train_test_split(
    X_per_patient, y_per_patient, test_size=0.2, random_state=42
)
X_train = X_train_3d.reshape(-1, n_features)
X_test = X_test_3d.reshape(-1, n_features)

y_train = np.repeat(y_train_1d, 3)
y_test = np.repeat(y_test_1d, 3)




param_grid = {
    'n_neighbors': [3, 5, 7, 9, 11, 15],
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan']
}

selector = SelectKBest(score_func=f_classif, k=50)
X_train = selector.fit_transform(X_train, y_train)
X_test = selector.transform(X_test)
X_train = selector.fit_transform(X_train, y_train)
X_test = selector.transform(X_test)
grid = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5, scoring='f1')
grid.fit(X_train, y_train)

clf = grid.best_estimator_
print(f"Melhores parâmetros com SelectKBest: {grid.best_params_}")

# O seu novo melhor modelo
clf = grid.best_estimator_
print(f"Melhores parâmetros encontrados: {grid.best_params_}")

KNeighborsClassifier(...)


# Generate predictions with the best model
y_pred = clf.predict(X_test)
f1= f1_score(y_test,y_pred) 
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

print("\n" + "="*40)
print("         MATRIZ DE CONFUSÃO")
print("="*40)
print(f"Verdadeiros Positivos (TP): {tp}")
print(f"Verdadeiros Negativos (TN): {tn}")
print(f"Falsos Positivos (FP):      {fp}") 
print(f"Falsos Negativos (FN):      {fn}") 
print("-" * 40)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("f1:", f1)