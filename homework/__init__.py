"""Homework: Clasificación básica de imágenes."""

import pickle
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def train_digit_classifier():
    """Entrena un clasificador para el dataset de dígitos."""
    
    # Cargar el dataset de dígitos
    digits = datasets.load_digits(return_X_y=True)
    X, y = digits
    
    # Dividir en entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Crear y entrenar el clasificador
    # RandomForestClassifier es conocido por su alta precisión en este tipo de problemas
    clf = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2
    )
    
    # Entrenar el modelo
    clf.fit(X_train, y_train)
    
    # Verificar la precisión
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Precisión en conjunto de prueba: {accuracy:.4f}")
    
    # Guardar el modelo entrenado
    with open("homework/estimator.pkl", "wb") as file:
        pickle.dump(clf, file)
    
    print("Modelo guardado exitosamente en homework/estimator.pkl")
    
    return clf, accuracy


if __name__ == "__main__":
    # Ejecutar el entrenamiento cuando se ejecute el archivo directamente
    clf, accuracy = train_digit_classifier()
    
    if accuracy > 0.96:
        print("✅ El modelo cumple con la precisión requerida (>0.96)")
    else:
        print("❌ El modelo no cumple con la precisión requerida")
