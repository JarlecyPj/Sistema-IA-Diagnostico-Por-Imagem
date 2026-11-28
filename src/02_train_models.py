import joblib
import numpy as np
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.cluster import KMeans
import tensorflow as tf
from tensorflow.keras import layers, models

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("outputs/models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Semente para reprodutibilidade científica
np.random.seed(42)
tf.random.set_seed(42)

def treinar_modelos():
    X_train = np.load(PROCESSED_DIR / "X_train.npy")
    X_test = np.load(PROCESSED_DIR / "X_test.npy")
    y_train = np.load(PROCESSED_DIR / "y_train.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")
    classes = np.load(PROCESSED_DIR / "classes.npy")
    num_classes = len(classes)

 
    # 1. MODELO SUPERVISIONADO : PCA + SVM + GridSearchCV
   
    print("\n [1/3] Treinando Modelo Supervisionado: Pipeline(PCA + SVM) com GridSearchCV...")
    X_train_flat = X_train.reshape(len(X_train), -1)
    X_test_flat = X_test.reshape(len(X_test), -1)

    pipeline_svm = Pipeline([
        ("pca", PCA(random_state=42)),
        ("svm", SVC(probability=True, random_state=42))
    ])

    param_grid = {
        "pca__n_components": [30, 50],
        "svm__C": [1, 10],
        "svm__kernel": ["rbf", "linear"]
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_svm = GridSearchCV(pipeline_svm, param_grid, cv=cv, scoring="f1_weighted", n_jobs=-1)
    grid_svm.fit(X_train_flat, y_train)

    print(f"   Melhores Hiperparâmetros SVM: {grid_svm.best_params_}")
    print(f"   Melhor F1-Score (Validação Cruzada 5-Fold): {grid_svm.best_score_:.4f}")
    joblib.dump(grid_svm.best_estimator_, MODELS_DIR / "svm_best_model.pkl")


    # 2. MODELO DE DEEP LEARNING (2º PARADIGMA): CNN 2D

    print("\n [2/3] Treinando Modelo de Deep Learning: Rede Neural Convolucional (CNN)...")
    X_train_cnn = np.expand_dims(X_train, axis=-1)
    X_test_cnn = np.expand_dims(X_test, axis=-1)

    cnn = models.Sequential([
        layers.Input(shape=(X_train.shape[1], X_train.shape[2], 1)),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(1 if num_classes == 2 else num_classes,
                     activation="sigmoid" if num_classes == 2 else "softmax")
    ])

    loss_fn = "binary_crossentropy" if num_classes == 2 else "sparse_categorical_crossentropy"
    cnn.compile(optimizer="adam", loss=loss_fn, metrics=["accuracy"])

    history = cnn.fit(
        X_train_cnn, y_train,
        validation_split=0.15,
        epochs=15,
        batch_size=32,
        verbose=1
    )

    cnn.save(MODELS_DIR / "cnn_model.keras")
    np.save(MODELS_DIR / "cnn_history.npy", history.history)

  
    # 3. MODELO NÃO SUPERVISIONADO

    print("\n [3/3] Treinando Modelo Não Supervisionado (Bônus): K-Means...")
    pca_cluster = PCA(n_components=30, random_state=42)
    X_train_pca = pca_cluster.fit_transform(X_train_flat)
    X_test_pca = pca_cluster.transform(X_test_flat)

    kmeans = KMeans(n_clusters=num_classes, random_state=42, n_init=10)
    kmeans.fit(X_train_pca)

    joblib.dump((pca_cluster, kmeans), MODELS_DIR / "kmeans_model.pkl")
    print("\n Todos os 3 modelos treinados e salvos com sucesso em outputs/models/!")

if __name__ == "__main__":
    treinar_modelos()