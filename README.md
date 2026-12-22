# 🎫 Triagem e Agrupamento Inteligente de Chamados com NLP

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.36%2B-FF4B4B?logo=streamlit&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/Sentence%20Transformers-multilingual--e5--small-FFD21E)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Clustering%20%26%20LogReg-F7931E?logo=scikit-learn&logoColor=white)

Sistema de **triagem semântica de chamados** (`triagem-chamados-nlp`) que analisa o significado das mensagens — mesmo quando descritas com palavras diferentes — para **descobrir problemas recorrentes** ou **rotear automaticamente tickets** para equipes técnicas de suporte e manutenção industrial.

---

## 🎯 Os 3 Modos da Aplicação

| Modo | Quando usar | Como funciona |
| :--- | :--- | :--- |
| **1. Clustering Automático (Não Supervisionado)** | Você **não tem categorias prévias** e quer descobrir quais falhas estão se repetindo. | Agrupa embeddings com `AgglomerativeClustering` (`ward` / `cosine`) ou `KMeans`, gera temas via **`c-TF-IDF`** (unigramas e bigramas com stopwords industriais) e extrai a frase mais próxima do centroide. |
| **2. Classificação por Equipes (Zero-Shot Multi-Protótipos)** | Você **já tem equipes definidas**, mas **ainda não possui histórico rotulado**. | Usa `intfloat/multilingual-e5-small` com **3 frases conceituais por equipe** e **`max-pooling`** por similaridade de cosseno para rotear entre *Elétrica*, *Mecânica*, *Automação/CLP*, *Hidráulica/Pneumática* e *Predial/Utilidades*. |
| **3. Classificador Supervisionado (Few-Shot / `LogisticRegression`)** | Você **já possui um histórico rotulado** (mesmo pequeno, ex.: 50–100 chamados). | Treina uma `LogisticRegression(C=5.0, max_iter=1000, class_weight="balanced")` sobre embeddings congelados em segundos, classificando novos chamados com probabilidade (`predict_proba`) e margem de confiança. |

---

## 🏗️ Arquitetura e Fluxo do Pipeline

```text
Entrada CSV (exemplo ou upload)
   │
   ▼
Limpeza e padronização de texto
   │
   ▼
Embeddings semânticos (`intfloat/multilingual-e5-small` / `MiniLM-L12-v2`)
   ├── E5: prefixos automáticos `passage: ` (base/protótipos) e `query: ` (consultas)
   │
   ├──► Modo 1: Clustering (Ward / Cosine / KMeans) + c-TF-IDF (1–2 gramas)
   ├──► Modo 2: Zero-Shot Multi-Protótipos (max-pooling) + Softmax calibrado
   └──► Modo 3: Few-Shot (`LogisticRegression` balanceada) + `predict_proba`
   │
   ▼
Métricas (Silhouette / Confiança Calibrada / Margem 1ª vs 2ª equipe) + Download CSV
```

---

## 📸 Benchmark Visual

![Benchmark no Teste Cego v4](docs/img/benchmark.png)


### Dashboard de Clustering Automático
![Dashboard Principal](docs/img/app-dashboard.png)

### Teste Rápido de Classificação (Tempo Real)
![Teste Rápido em Tempo Real](docs/img/app-teste-rapido.png)


---

## 📊 Resultados Reais & Teste Cego (Benchmark)

Todos os experimentos industriais foram avaliados em bases de **50 chamados** divididos igualmente em 5 áreas (*Elétrica*, *Mecânica*, *Automação/CLP*, *Hidráulica/Pneumática*, *Predial/Utilidades*), sendo **`v4` um conjunto de teste cego totalmente inédito** (sem ajuste de vocabulário):

| Abordagem | `v2` (50) | `v3` (50) | `v4` **Teste Cego (50)** | Observações |
| :--- | :---: | :---: | :---: | :--- |
| `e5-small` + bônus léxico *(heurística inicial)* | 92.0% | 96.0% | **58.0%** (`ARI 0.2303`) | Overfitting detectado entre `v3` e `v4` e removido do fluxo padrão. |
| `mDeBERTa-v3-base-mnli-xnli` *(NLI Zero-Shot)* | 22.0% | 24.0% | **24.0%** (`ARI 0.0436`) | Removido por baixa precisão em rótulos compostos e lentidão (~10× mais lento em CPU). |
| **`e5-small` Multi-Protótipos (sem bônus)** | **74.0%** | **68.0%** | **66.0%** (`ARI 0.3387`) | Distribuição equilibrada no `v4` (`8 / 9 / 10 / 11 / 12`), generalização consistente. |
| **`LogisticRegression` (`v2 + v3` → `v4`)** | — | — | **72.0%** (`ARI 0.4445`) | **36/50** no teste cego, margem média de **+6.6 p.p.** entre 1ª e 2ª equipe. |

### Principais Aprendizados Técnicos
- **Por que removemos o bônus léxico e o `mDeBERTa` NLI:** o bônus por palavras-chave inflava artificialmente o `v3` (`96%`) mas não generalizava para vocabulário inédito no `v4` (`58%`). Já o `mDeBERTa` NLI interpretava literalmente rótulos com barra (ex.: `Automação/CLP`) e concentrava até `60%` dos tickets em *Mecânica*, além do alto custo em CPU.
- **Multi-protótipos resolveram a diluição semântica:** listas longas de substantivos diluíam o vetor médio de *Elétrica* (que chegou a acertar apenas `1/10` sem bônus no `v4`). Substituir por 3 frases conceituais + `max-pooling` restaurou a cobertura de *Elétrica* (`8/50` predições no `v4`, `6/10` acertos) mantendo equilíbrio entre todas as áreas.
- **Margem de confiança (1ª vs. 2ª equipe):** como os cossenos do `e5-small` ficam comprimidos entre `82%` e `87%`, exibir a confiança calibrada (softmax com temperatura) e a **margem em pontos percentuais (p.p.)** torna imediato identificar decisões seguras versus empates técnicos.

---

## 🛠️ Stack Tecnológica

- **Linguagem:** Python 3.10+
- **Embeddings / NLP:** `sentence-transformers` (`intfloat/multilingual-e5-small`, `paraphrase-multilingual-MiniLM-L12-v2`)
- **Clustering & ML:** `scikit-learn` (`AgglomerativeClustering`, `KMeans`, `TfidfVectorizer`, `LogisticRegression`, `silhouette_score`)
- **Dados & Visualização:** `pandas`, `numpy`, `altair`
- **Interface Web:** `streamlit`

---

## 📁 Estrutura de Pastas

```text
triagem-chamados-nlp/
├── app.py                              # Interface web interativa em Streamlit
├── clustering.py                       # Pipeline de embeddings, clustering, Zero-Shot e Supervisionado
├── requirements.txt                    # Dependências do projeto
├── .gitignore                          # Regras de exclusão do repositório
├── README.md                           # Documentação e resultados de benchmark
└── data/
    ├── chamados.csv                    # Dataset de exemplo de suporte (40 chamados)
    ├── chamados_industriais_v2.csv     # Base industrial de referência/treino (50 chamados)
    └── chamados_industriais_v3.csv     # Base industrial de referência/treino (50 chamados)
```

---

## 🚀 Como Executar Localmente

```bash
# 1. Clone o repositório
git clone https://github.com/RogerGuiSilva/triagem-chamados-nlp.git
cd triagem-chamados-nlp

# 2. Crie e ative um ambiente virtual
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 3. Instale as dependências
pip install -r requirements.txt

# 4. Execute a aplicação Streamlit
streamlit run app.py
```

Para testar apenas o pipeline no terminal:

```bash
python clustering.py
```

---

## 📄 Exemplo de Uso e Saída

- **Entrada:** qualquer CSV com pelo menos uma coluna de texto (ex.: `id,data,canal,mensagem` ou `id,descricao`). A aplicação detecta automaticamente separadores `,` ou `;` e codificação `UTF-8` ou `Latin-1`.
- **Saída (`chamados_agrupados.csv`):** preserva todas as colunas originais e adiciona:
  - `cluster_id`: identificador numérico do grupo/equipe (`0..K-1`, ordenado por volume)
  - `tema_grupo`: tema gerado pelo `c-TF-IDF` (Clustering) ou nome da equipe (Zero-Shot / Supervisionado)
  - `confianca_calibrada` e `margem_confianca_pp` *(nos modos Zero-Shot e Supervisionado)*
