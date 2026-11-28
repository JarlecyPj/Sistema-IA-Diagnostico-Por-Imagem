import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, silhouette_score, adjusted_rand_score
)
import tensorflow as tf

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("outputs/models")
FIGURES_DIR = Path("outputs/figures")
METRICS_DIR = Path("outputs/metrics")
METRICS_DIR.mkdir(parents=True, exist_ok=True)

def avaliar_e_gerar_graficos():
    X_test = np.load(PROCESSED_DIR / "X_test.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")
    classes = np.load(PROCESSED_DIR / "classes.npy")
    num_classes = len(classes)

    X_test_flat = X_test.reshape(len(X_test), -1)
    X_test_cnn = np.expand_dims(X_test, axis=-1)

    # Carregar modelos
    
    svm_model = joblib.load(MODELS_DIR / "svm_best_model.pkl")
    cnn_model = tf.keras.models.load_model(MODELS_DIR / "cnn_model.keras")
    cnn_history = np.load(MODELS_DIR / "cnn_history.npy", allow_pickle=True).item()
    pca_cluster, kmeans_model = joblib.load(MODELS_DIR / "kmeans_model.pkl")

    # Predições Supervisionadas

    y_pred_svm = svm_model.predict(X_test_flat)
    y_prob_svm = svm_model.predict_proba(X_test_flat)

    y_prob_cnn_raw = cnn_model.predict(X_test_cnn)
    if num_classes == 2:
        y_pred_cnn = (y_prob_cnn_raw.ravel() >= 0.5).astype(int)
        y_prob_cnn = np.column_stack([1 - y_prob_cnn_raw.ravel(), y_prob_cnn_raw.ravel()])
    else:
        y_pred_cnn = np.argmax(y_prob_cnn_raw, axis=1)
        y_prob_cnn = y_prob_cnn_raw

    # Predições Não Supervisionadas (K-Means)

    X_test_pca = pca_cluster.transform(X_test_flat)
    clusters_test = kmeans_model.predict(X_test_pca)
    sil_score = silhouette_score(X_test_pca, clusters_test)
    ari_score = adjusted_rand_score(y_test, clusters_test)

    # Tabela de Métricas

    resultados = [
        {
            "Paradigma": "Supervisionado (Obrigatório)",
            "Modelo": "PCA + SVM (GridSearchCV)",
            "Acurácia": round(accuracy_score(y_test, y_pred_svm), 4),
            "Precisão": round(precision_score(y_test, y_pred_svm, average="weighted"), 4),
            "Recall": round(recall_score(y_test, y_pred_svm, average="weighted"), 4),
            "F1-Score": round(f1_score(y_test, y_pred_svm, average="weighted"), 4),
            "Métrica Extra": f"ROC-AUC: {auc(*roc_curve(y_test, y_prob_svm[:, 1])[:2]):.4f}" if num_classes == 2 else "-"
        },
        {
            "Paradigma": "Deep Learning (2º Paradigma)",
            "Modelo": "CNN 2D",
            "Acurácia": round(accuracy_score(y_test, y_pred_cnn), 4),
            "Precisão": round(precision_score(y_test, y_pred_cnn, average="weighted"), 4),
            "Recall": round(recall_score(y_test, y_pred_cnn, average="weighted"), 4),
            "F1-Score": round(f1_score(y_test, y_pred_cnn, average="weighted"), 4),
            "Métrica Extra": f"ROC-AUC: {auc(*roc_curve(y_test, y_prob_cnn[:, 1])[:2]):.4f}" if num_classes == 2 else "-"
        },
        {
            "Paradigma": "Não Supervisionado (Bônus)",
            "Modelo": "PCA + K-Means",
            "Acurácia": "-",
            "Precisão": "-",
            "Recall": "-",
            "F1-Score": "-",
            "Métrica Extra": f"Silhouette: {sil_score:.4f} | ARI: {ari_score:.4f}"
        }
    ]

    df_res = pd.DataFrame(resultados)
    df_res.to_csv(METRICS_DIR / "resultados_comparativos.csv", index=False)
    print("\n TABELA DE RESULTADOS FINAIS:")
    print(df_res.to_string(index=False))

    # 1. Matrizes de Confusão (SVM vs CNN)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, y_p, titulo in zip(axes, [y_pred_svm, y_pred_cnn], ["SVM (PCA + GridSearch)", "CNN 2D"]):
        cm = confusion_matrix(y_test, y_p)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax)
        ax.set_title(f"Matriz de Confusão - {titulo}")
        ax.set_ylabel("Classe Real")
        ax.set_xlabel("Classe Predita")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_matrizes_confusao.png", dpi=300)
    plt.close()

    # 2. Curva ROC Comparativa (para classificação binária)

    if num_classes == 2:
        plt.figure(figsize=(7, 5))
        for y_prob, nome in [(y_prob_svm[:, 1], "SVM"), (y_prob_cnn[:, 1], "CNN 2D")]:
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            plt.plot(fpr, tpr, label=f"{nome} (AUC = {auc(fpr, tpr):.4f})")
        plt.plot([0, 1], [0, 1], "k--", label="Aleatório (AUC = 0.50)")
        plt.title("Curva ROC Comparativa (Conjunto de Teste)")
        plt.xlabel("Taxa de Falsos Positivos (FPR)")
        plt.ylabel("Taxa de Verdadeiros Positivos (TPR / Recall)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "06_curva_roc.png", dpi=300)
        plt.close()

    # 3. Curva de Treinamento da CNN

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(cnn_history["accuracy"], label="Treino")
    ax1.plot(cnn_history["val_accuracy"], label="Validação")
    ax1.set_title("CNN - Evolução da Acurácia")
    ax1.set_xlabel("Época")
    ax1.legend()

    ax2.plot(cnn_history["loss"], label="Treino")
    ax2.plot(cnn_history["val_loss"], label="Validação")
    ax2.set_title("CNN - Evolução da Perda (Loss)")
    ax2.set_xlabel("Época")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "07_cnn_treinamento.png", dpi=300)
    plt.close()

    # 4. Visualização dos Clusters K-Means vs Classes Reais

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for c in range(num_classes):
        ax1.scatter(X_test_pca[clusters_test == c, 0], X_test_pca[clusters_test == c, 1], label=f"Cluster {c}", alpha=0.6)
    ax1.set_title(f"Agrupamento K-Means (Silhouette = {sil_score:.3f})")
    ax1.set_xlabel("PC1")
    ax1.set_ylabel("PC2")
    ax1.legend()

    for i, classe in enumerate(classes):
        ax2.scatter(X_test_pca[y_test == i, 0], X_test_pca[y_test == i, 1], label=classe, alpha=0.6)
    ax2.set_title("Rótulos Reais (Ground Truth)")
    ax2.set_xlabel("PC1")
    ax2.set_ylabel("PC2")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "08_kmeans_clusters.png", dpi=300)
    plt.close()

    print("\n Gráficos salvos em outputs/figures/ e tabela salva em outputs/metrics/resultados_comparativos.csv!")

if __name__ == "__main__":
    avaliar_e_gerar_graficos()