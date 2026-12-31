# Triagem e Agrupamento de Chamados com NLP

[![CI](https://github.com/RogerGuiSilva/triagem-chamados-nlp/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/RogerGuiSilva/triagem-chamados-nlp/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.36%2B-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikit-learn&logoColor=white)

Aplicação em Python e Streamlit para **triagem semântica de chamados** em texto livre. A partir de um arquivo CSV, o sistema agrupa relatos recorrentes ou sugere a equipe responsável usando embeddings multilíngues (`Sentence Transformers`) e `scikit-learn`.

---

## Problema e Solução

Equipes de suporte e manutenção recebem chamados descritos com vocabulário variado, o que dificulta identificar falhas recorrentes e direcionar tickets manualmente. A aplicação oferece três modos em uma mesma interface:

| Modo | Quando usar | Como funciona |
| :--- | :--- | :--- |
| **Clustering automático** | Sem categorias prévias | `AgglomerativeClustering` (`ward`/`euclidean` sobre vetores L2-normalizados ou `average`/`cosine` por limiar) ou `KMeans`, com extração de temas via `c-TF-IDF` (1–2 gramas). |
| **Zero-Shot multi-protótipos** | Equipes definidas, sem histórico rotulado | 3 frases conceituais por equipe (`Elétrica`, `Mecânica`, `Automação/CLP`, `Hidráulica/Pneumática`, `Predial/Utilidades`), `max-pooling` por similaridade de cosseno e bônus léxico opcional (desativado por padrão). |
| **Supervisionado (Few-Shot)** | Histórico rotulado disponível | `LogisticRegression(C=5.0, max_iter=1000, class_weight="balanced", random_state=42)` sobre embeddings congelados. |

---

## Arquitetura do Pipeline NLP

```mermaid
flowchart LR
    CSV["Entrada CSV\n(exemplo ou upload)"] --> PRE["Pré-processamento\nlimpeza + normalização"]
    PRE --> EMB["Embeddings L2-normalizados\nE5 (passage/query) ou MiniLM"]
    EMB --> CLU["Clustering\nAgglomerative / KMeans + c-TF-IDF"]
    EMB --> ZS["Multi-protótipos\nmax-pooling + softmax (T=0.025)"]
    EMB --> SUP["Supervisionado\nLogisticRegression (predict_proba)"]
    CLU --> UI["Streamlit\nmétricas, gráficos, detalhe e CSV"]
    ZS --> UI
    SUP --> UI
```

---

## Tecnologias Utilizadas

- **Linguagem:** Python 3.10+ (validado em 3.11)
- **Embeddings:** `sentence-transformers` (`intfloat/multilingual-e5-small`, `paraphrase-multilingual-MiniLM-L12-v2`)
- **ML e Clustering:** `scikit-learn` (`AgglomerativeClustering`, `KMeans`, `TfidfVectorizer`, `LogisticRegression`, `silhouette_score`)
- **Dados e Visualização:** `pandas`, `numpy`, `altair`
- **Interface:** `streamlit`
- **Testes e CI:** `pytest`, GitHub Actions

---

## Capturas da Aplicação

### Dashboard de Clustering Automático
![Dashboard Principal](docs/img/app-dashboard.png)

### Teste Rápido de Classificação
![Teste Rápido](docs/img/app-teste-rapido.png)

### Gráfico Histórico de Benchmark
![Benchmark Histórico](docs/img/benchmark.png)

---

## Metodologia Experimental e Resultados Históricos

Os números abaixo são **resultados históricos reportados** durante o desenvolvimento do projeto, comparando abordagens em bases industriais de 50 chamados (5 equipes).

| Abordagem | `v4` (Histórico Reportado) | Observações |
| :--- | :---: | :--- |
| `e5-small` + bônus léxico *(heurística inicial)* | **58,0%** (`ARI 0.2303`) | Heurística removida do fluxo padrão (mantida apenas como opção desativada). |
| `e5-small` multi-protótipos *(sem bônus)* | **66,0%** (`ARI 0.3387`) | 3 frases conceituais por equipe com `max-pooling`. |
| `LogisticRegression` (`v2 + v3` → `v4`) | **72,0%** (`ARI 0.4445`) | Classificador linear sobre embeddings congelados. |

**Ressalvas obrigatórias sobre os resultados históricos:**
- O dataset `v4` original **não está no repositório** e não foi localizado durante a revisão.
- Os **scripts originais de benchmark não foram encontrados**.
- Portanto, os resultados históricos **não puderam ser reproduzidos** nem auditados independentemente a partir dos arquivos versionados.
- A **independência experimental** do `v4` em relação a ajustes anteriores não pôde ser confirmada.
- A **origem dos datasets** não está documentada no repositório.
- Esses números **não comprovam generalização** para chamados industriais reais.

---

## Confiança, Scores e Identificadores

| Termo | O que representa no código |
| :--- | :--- |
| **Similaridade de cosseno** | Produto interno entre embeddings L2-normalizados (`[-1, 1]`, exibido em escala percentual `0–100%`). |
| **Confiança relativa (softmax)** | Aplicada no modo Zero-Shot com temperatura fixa `0.025` (`_calibrated_confidence`). **Não** é probabilidade estatisticamente calibrada. |
| **Probabilidade estimada** | Saída de `predict_proba` da `LogisticRegression` no modo supervisionado. **Não** passou por calibração pós-hoc (ex.: ECE, Brier Score ou Platt scaling). |
| **Probabilidade calibrada** | Requer conjunto independente de calibração e métricas próprias — **inexistentes** neste repositório. |

> **Compatibilidade:** o identificador interno `confianca_calibrada` (nome da coluna em `df_resultado`, no CSV exportado e em chaves de dicionário) foi mantido para não quebrar integrações existentes. Na interface, os rótulos exibidos ao usuário já diferenciam `Score rel. (%)` / `Confiança relativa (softmax)` (Zero-Shot) de `Prob. estimada (%)` / `Probabilidade estimada` (Supervisionado).

---

## Datasets e Integridade

| Arquivo | Registros | Colunas | Observações |
| :--- | :---: | :--- | :--- |
| `data/chamados.csv` | 40 | `id, data, canal, mensagem` | Base de exemplo de suporte (sem rótulos de equipe). |
| `data/chamados_industriais_v2.csv` | 50 | `id, descricao` | Base industrial usada no treino pré-carregado. |
| `data/chamados_industriais_v3.csv` | 50 | `id, descricao` | Base industrial usada no treino pré-carregado. |

Os arquivos `v2` e `v3` **não possuem coluna `equipe`**. Em `app.py`, `_assign_positional_industrial_labels` atribui os rótulos por posição (10 exemplos por equipe, em ordem fixa). Para evitar atribuições silenciosas após edições indevidas, `load_preloaded_industrial_train` valida colunas esperadas, quantidade de linhas (`50`) e o **SHA-256 normalizado com fins de linha LF** (compatível entre checkout Windows/CRLF e Ubuntu/LF).

---

## Testes Automatizados e CI

A suíte local em `tests/test_pipeline.py` possui **12 testes aprovados** em ambiente isolado (`.venv`, Python 3.11.9) usando `FakeEmbeddingModel` (mock determinístico, sem download de modelos reais):

- **Pipeline e dados:** limpeza/tokenização, prefixos E5, leitura de CSV (incluindo vazio), validação de colunas/entradas e validação posicional + SHA-256 de `v2`/`v3`.
- **Clustering:** `AgglomerativeClustering`, `KMeans`, casos extremos (`n_clusters`), `run_clustering_pipeline` e extração `c-TF-IDF`.
- **Classificação:** normalização L2, bônus léxico, empate/margem, propriedades do softmax e `LogisticRegression` em embeddings sintéticos.

Esses testes verificam lógica e contratos do código; **não** medem acurácia semântica com modelos reais.

- **CI remota:** a execução histórica [`52458773370`](https://github.com/RogerGuiSilva/triagem-chamados-nlp/actions/runs/52458773370) validou a versão anterior com **7 testes**. A nova suíte de **12 testes** e o workflow atualizado (`actions/checkout@v6` e `actions/setup-python@v6`) ainda aguardam validação remota após o push.

---

## Instalação e Execução

```bash
git clone https://github.com/RogerGuiSilva/triagem-chamados-nlp.git
cd triagem-chamados-nlp

# Criar e ativar ambiente virtual (Python 3.11)
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# Aplicação (dependências de execução)
python -m pip install -r requirements.txt

# Desenvolvimento e testes (inclui requirements.txt + pytest)
python -m pip install -r requirements-dev.txt
python -m pytest -v

# Executar interface web (o primeiro uso baixa o modelo de embeddings do Hugging Face)
streamlit run app.py
```

---

## Estrutura do Repositório

```text
triagem-chamados-nlp/
├── .github/workflows/ci.yml            # Workflow de CI (pip check, py_compile, pytest)
├── app.py                              # Interface web em Streamlit e validação de v2/v3
├── clustering.py                       # Pipeline NLP: embeddings, clustering, zero-shot e supervisionado
├── data/
│   ├── chamados.csv                    # Dataset de exemplo (40 registros)
│   ├── chamados_industriais_v2.csv     # Dataset industrial v2 (50 registros)
│   └── chamados_industriais_v3.csv     # Dataset industrial v3 (50 registros)
├── docs/img/                           # Capturas da interface e gráfico histórico de benchmark
├── tests/test_pipeline.py              # 12 testes unitários determinísticos (com mocks)
├── requirements.txt                    # Dependências da aplicação
├── requirements-dev.txt                # Dependências de desenvolvimento (pytest)
└── README.md
```

---

## Limitações Técnicas

- Resultados históricos de benchmark (`58%`, `66%`, `72%`) não são reproduzíveis por ausência do dataset `v4` e dos scripts originais.
- Não há validação estatística de calibração da confiança.
- Os datasets `v2` e `v3` não têm coluna explícita de rótulo; a carga pré-definida depende de ordem posicional protegida por SHA-256.
- A origem dos dados não está documentada no repositório.
- O primeiro uso da aplicação real exige download de modelos de embeddings do Hugging Face.
