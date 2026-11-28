import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

# Configurações
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
FIGURES_DIR = Path("outputs/figures")
IMG_SIZE = 64  # 64x64 garante execução rápida no SVM e na CNN
MAX_SAMPLES_PER_CLASS = 800  # Limite balanceado para treino rápido e sem viés de classe

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

def carregar_dataset():
    print("🔍 Varrendo diretórios em data/raw...")
    extensoes_validas = {".jpg", ".jpeg", ".png", ".bmp"}
    imagens_por_classe = {}

    for root, _, files in os.walk(RAW_DIR):
        imgs = [Path(root) / f for f in files if Path(f).suffix.lower() in extensoes_validas]
        if imgs:
            classe = Path(root).name.upper()
            imagens_por_classe.setdefault(classe, []).extend(imgs)

    if not imagens_por_classe:
        raise FileNotFoundError("Nenhuma imagem encontrada em data/raw! Verifique se extraiu o ZIP.")

    classes_ordenadas = sorted(imagens_por_classe.keys())
    print(f" Classes detectadas: {classes_ordenadas}")

    X_list, y_list = [], []
    corrompidas = 0

    for idx, classe in enumerate(classes_ordenadas):
        caminhos = imagens_por_classe[classe][:MAX_SAMPLES_PER_CLASS]
        print(f"   -> Processando classe '{classe}': {len(caminhos)} imagens...")
        for img_path in caminhos:
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                corrompidas += 1
                continue
            img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            X_list.append(img_resized)
            y_list.append(idx)

    print(f"🧹 Limpeza concluída: {corrompidas} imagens corrompidas/inválidas descartadas.")
    X = np.array(X_list, dtype=np.float32) / 255.0  # Normalização [0, 1]
    y = np.array(y_list, dtype=np.int32)
    return X, y, classes_ordenadas

def gerar_graficos_eda_e_reducao(X, y, classes):
    # 1. Gráfico de Distribuição das Classes (EDA)
    plt.figure(figsize=(7, 4))
    contagens = [np.sum(y == i) for i in range(len(classes))]
    sns.barplot(x=classes, y=contagens, palette="viridis")
    plt.title("Distribuição de Imagens por Classe (Após Balanceamento)")
    plt.ylabel("Quantidade de Amostras")
    plt.xlabel("Classe Diagnóstica")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_eda_distribuicao_classes.png", dpi=300)
    plt.close()

    # 2. Amostras Visuais de Cada Classe
    fig, axes = plt.subplots(1, len(classes), figsize=(4 * len(classes), 4))
    if len(classes) == 1:
        axes = [axes]
    for i, classe in enumerate(classes):
        idx_exemplo = np.where(y == i)[0][0]
        axes[i].imshow(X[idx_exemplo], cmap="gray")
        axes[i].set_title(f"Classe: {classe}\n({IMG_SIZE}x{IMG_SIZE} px)")
        axes[i].axis("off")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_eda_amostras_raio_x.png", dpi=300)
    plt.close()

    # 3. PCA (2D para visualização + Variância Explicada Acumulada)
    X_flat = X.reshape(len(X), -1)
    pca_full = PCA(n_components=min(100, X_flat.shape[0], X_flat.shape[1]), random_state=42)
    X_pca = pca_full.fit_transform(X_flat)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for i, classe in enumerate(classes):
        ax1.scatter(X_pca[y == i, 0], X_pca[y == i, 1], label=classe, alpha=0.6, s=20)
    ax1.set_title("Projeção PCA (2 Componentes Principais)")
    ax1.set_xlabel("PC1")
    ax1.set_ylabel("PC2")
    ax1.legend()

    var_acumulada = np.cumsum(pca_full.explained_variance_ratio_)
    ax2.plot(range(1, len(var_acumulada) + 1), var_acumulada, marker="o", markersize=3)
    ax2.axhline(y=0.90, color="r", linestyle="--", label="90% Variância Explicada")
    ax2.set_title("Variância Explicada Acumulada (PCA)")
    ax2.set_xlabel("Número de Componentes")
    ax2.set_ylabel("Variância Acumulada")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_pca_analise.png", dpi=300)
    plt.close()

    # 4. LDA (Análise Discriminante Linear)
    n_comp_lda = min(len(classes) - 1, 2)
    if n_comp_lda >= 1:
        lda = LDA(n_components=n_comp_lda)
        X_lda = lda.fit_transform(X_pca[:, :50], y)
        plt.figure(figsize=(7, 4))
        for i, classe in enumerate(classes):
            if n_comp_lda == 1:
                sns.kdeplot(X_lda[y == i, 0], label=classe, fill=True)
            else:
                plt.scatter(X_lda[y == i, 0], X_lda[y == i, 1], label=classe, alpha=0.6)
        plt.title("Separação das Classes via LDA (Linear Discriminant Analysis)")
        plt.xlabel("Componente Discriminante 1 (LD1)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "04_lda_separacao.png", dpi=300)
        plt.close()

if __name__ == "__main__":
    X, y, classes = carregar_dataset()
    gerar_graficos_eda_e_reducao(X, y, classes)

    # Divisão estratificada Treino (80%) / Teste (20%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    np.save(PROCESSED_DIR / "X_train.npy", X_train)
    np.save(PROCESSED_DIR / "X_test.npy", X_test)
    np.save(PROCESSED_DIR / "y_train.npy", y_train)
    np.save(PROCESSED_DIR / "y_test.npy", y_test)
    np.save(PROCESSED_DIR / "classes.npy", np.array(classes))

    print(" Pré-processamento finalizado! Arquivos salvos em data/processed/ e gráficos em outputs/figures/.")