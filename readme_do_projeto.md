# Sistema Inteligente para Análise e Classificação de Padrões em Imagens de Diagnóstico por Imagem

Projeto Final desenvolvido individualmente para a disciplina **Modelagem de Análise e Aquisição de Padrões em IA** (Curso de Sistemas de Informação — 8º Período EaD — Centro Universitário Salesiano - **UniSales**), sob orientação do Prof. Alexandre Barbosa de Souza.

---

## Sobre o Projeto

Este repositório implementa um ciclo completo de Ciência de Dados e Inteligência Artificial aplicado ao reconhecimento de padrões em radiografias de tórax (**Chest X-Ray Dataset**). O sistema engloba desde a ingestão, saneamento e análise exploratória das imagens brutas até o treinamento, otimização e avaliação comparativa de **três paradigmas de aprendizado de máquina**:

1. **Aprendizado Supervisionado (Obrigatório):** Pipeline de Análise de Componentes Principais (**PCA**) integrado a uma Máquina de Vetores de Suporte (**SVM**), otimizado via `GridSearchCV` com Validação Cruzada Estratificada (`5-Fold`).
2. **Deep Learning (2º Paradigma):** Rede Neural Convolucional Bidimensional (**CNN 2D**) operando diretamente sobre tensores de imagem em escala de cinza.
3. **Aprendizado Não Supervisionado (Paradigma Extra / Bônus):** Agrupamento via **K-Means** aplicado sobre o espaço reduzido pelo PCA para análise de separabilidade natural sem rótulos.

---

## Estrutura do Repositório

```text
SISTEMA-IA-DIAGNOSTICO-POR-IMAGEM/
├── data/
│   ├── raw/                  # Imagens originais extraídas do Kaggle (ignoradas no Git)
│   └── processed/            # Arrays NumPy (.npy) pré-processados (ignorados no Git)
├── notebooks/                # Notebooks auxiliares para testes exploratórios
├── outputs/
│   ├── figures/              # Gráficos exportados (EDA, PCA, LDA, Matriz de Confusão, Curvas, Clusters)
│   ├── metrics/              # Tabela consolidada de métricas (resultados_comparativos.csv)
│   └── models/               # Modelos treinados salvos localmente (ignorados no Git)
├── presentation/             # Slides da Demonstração de Competência
├── report/                   # Código-fonte LaTeX (Overleaf) e Relatório Técnico em PDF
├── src/
│   ├── 01_eda_preprocessing.py  # Limpeza, balanceamento, normalização, PCA e LDA
│   ├── 02_train_models.py       # Treinamento e ajuste de hiperparâmetros (SVM, CNN e K-Means)
│   └── 03_evaluate.py           # Cálculo de métricas e geração das visualizações
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Base de Dados e Pré-processamento

* **Origem:** [Chest X-Ray Dataset (Kaggle)](https://www.kaggle.com/datasets/muhammadrehan00/chest-xray-dataset)
* **Saneamento e Balanceamento:** Varredura automatizada para descarte de arquivos corrompidos e amostragem estratificada de **800 imagens por classe** (totalizando **2.400 radiografias** divididas em 80% para treino e 20% para teste cego).
* **Transformações:** Conversão para escala de cinza (`1 canal`), redimensionamento para `64x64` pixels (`4.096` atributos), normalização de intensidade no intervalo `[0, 1]` e redução de dimensionalidade via **PCA** e **LDA**.

---

## Resultados Obtidos (Conjunto de Teste)

| Paradigma | Modelo | Acurácia | Precisão | Recall | F1-Score | Métricas Complementares |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Supervisionado** | PCA (50 comp.) + SVM (`RBF`, `C=1`) | **0,7438** | **0,7580** | **0,7438** | 0,7382 | F1 Validação Cruzada (5-Fold): `0,7666` |
| **Deep Learning** | CNN 2D (15 Épocas) | 0,7417 | 0,7462 | 0,7417 | **0,7432** | Arquitetura Convolucional 2 Blocos |
| **Não Supervisionado** | PCA (30 comp.) + K-Means | — | — | — | — | Silhouette Score: `0,1844` \| ARI: `0,2804` |

---

## Como Executar o Projeto

### 1. Clonar o repositório e preparar o ambiente virtual
```bash
git clone https://github.com/JarlecyPj/Sistema-IA-Diagnostico-Por-Imagem.git
cd Sistema-IA-Diagnostico-Por-Imagem

python -m venv venv
# No Windows (PowerShell):
.\venv\Scripts\activate
```

### 2. Instalar as dependências
```bash
pip install -r requirements.txt
```

### 3. Preparar os dados
Baixe o dataset no Kaggle e extraia as pastas contendo as imagens para dentro de `data/raw/`.

### 4. Executar o pipeline em ordem
```bash
python src/01_eda_preprocessing.py
python src/02_train_models.py
python src/03_evaluate.py
```

---

## Autor

**Paulo Jarlecy Nunes Nascimento**  
Graduando em Sistemas de Informação — Centro Universitário Salesiano (UniSales)