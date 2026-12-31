"""Módulo de NLP e agrupamento semântico para triagem inteligente de chamados."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score

DEFAULT_MODEL_NAME = "intfloat/multilingual-e5-small"
AVAILABLE_MODELS = [
    "intfloat/multilingual-e5-small",
    "paraphrase-multilingual-MiniLM-L12-v2",
]

DEFAULT_INDUSTRIAL_TEAMS: Dict[str, List[str]] = {
    "Elétrica": [
        "Falha de energia elétrica, queda de tensão, curto-circuito ou disjuntor desarmando.",
        "Problema em painel elétrico, fiação, cabo, tomada, aterramento ou iluminação.",
        "Defeito em motor elétrico, contator, relé térmico, transformador ou fonte de alimentação.",
    ],
    "Mecânica": [
        "Desgaste, folga ou quebra em engrenagem, rolamento, eixo, polia, correia ou corrente.",
        "Barulho metálico, vibração excessiva, desalinhamento ou travamento mecânico de peça.",
        "Falha em redutor, transmissão, freio mecânico, mola, bucha ou estrutura metálica.",
    ],
    "Automação/CLP": [
        "Falha de sensor, leitor, medição, sinal analógico ou leitura incorreta de instrumento.",
        "Problema em CLP, IHM, tela touch, programa, lógica de controle ou intertravamento.",
        "Perda de comunicação de rede industrial, supervisório, firmware ou servoacionamento.",
    ],
    "Hidráulica/Pneumática": [
        "Vazamento de óleo hidráulico, fluido ou perda de pressão no circuito hidráulico.",
        "Vazamento de ar comprimido, baixa pressão pneumática, mangueira, engate ou válvula de ar.",
        "Falha em cilindro, pistão, bomba hidráulica, pressostato, acumulador ou unidade FRL.",
    ],
    "Predial/Utilidades": [
        "Problema estrutural no galpão, telhado, goteira, parede, infiltração, piso, porta ou janela.",
        "Falha em ar-condicionado, chiller, ventilação, exaustão ou refrigeração de ambiente.",
        "Manutenção hidráulica predial, ralo, caixa de gordura, esgoto, banheiro, vestiário ou bebedouro.",
    ],
}

# Stopwords comuns em português (armazenadas sem acento para comparação uniforme)
_RAW_STOPWORDS = {
    "a", "acerca", "agora", "ai", "ainda", "alguem", "algum", "alguma", "algumas",
    "alguns", "ali", "antes", "ao", "aos", "apenas", "apos", "aqui", "as", "assim",
    "ate", "atraves", "bem", "boa", "bom", "cada", "cade", "caso", "coisa", "com",
    "como", "consegue", "consegui", "conseguindo", "consigo", "consta", "contra",
    "da", "dar", "das", "de", "depois", "desde", "dessa", "desse", "desta", "deste",
    "deu", "dia", "dias", "disso", "diz", "do", "dois", "dos", "duas", "durante",
    "e", "ela", "elas", "ele", "eles", "em", "enquanto", "entao", "entre", "era",
    "essa", "esse", "esta", "estao", "estar", "estas", "estava", "este", "estes",
    "estou", "eu", "faco", "faz", "fazer", "feita", "feito", "fez", "fica", "ficou",
    "fiz", "foi", "for", "fora", "foram", "fui", "galera", "gente", "gostaria",
    "ha", "hoje", "hora", "horas", "isso", "isto", "ja", "jeito", "la", "lado",
    "logo", "mais", "mas", "me", "mes", "mesma", "mesmo", "meu", "meus", "mim",
    "minha", "minhas", "muita", "muitas", "muito", "muitos", "na", "nada", "nao",
    "nas", "nem", "nenhum", "nenhuma", "nessa", "nesse", "nesta", "neste", "no",
    "nos", "nossa", "nosso", "nova", "novo", "num", "numa", "nunca", "o", "oi",
    "ola", "onde", "ontem", "os", "ou", "outra", "outro", "para", "parece", "pede",
    "pedi", "pegar", "pela", "pelas", "pelo", "pelos", "pessoal", "pode", "podem",
    "pois", "por", "porque", "pouco", "pra", "preciso", "pro", "proprio", "qual",
    "quando", "quanto", "que", "quem", "quer", "quero", "saber", "saiu", "se",
    "seja", "sem", "semana", "sempre", "sendo", "ser", "sera", "seu",
    "seus", "sim", "so", "sobre", "sou", "sua", "suas", "ta", "talvez", "tambem",
    "tanto", "tarde", "tem", "tempo", "tenho", "tenta", "tentando", "tentei", "tento", "ter",
    "teve", "tinha", "to", "toda", "todas", "todo", "todos", "tres", "tudo", "um",
    "uma", "umas", "uns", "urgente", "vai", "vamos", "varias", "varios", "vejo",
    "vem", "vez", "vezes", "via", "voce", "voces", "vou", "aqui", "ainda", "agora",
    "aparece", "apareceu", "apareceram", "favor", "toda", "noite", "manha",
    "sair", "esta", "estamos", "essa", "isso", "dessa", "desse", "disse",
    "falar", "continuo", "ainda", "passada", "passado", "antes", "mesmo",
    "nenhum", "nenhuma", "conforme", "apenas", "porem", "todavia", "entretanto",
    "sobre", "ate", "apos", "além", "alem", "fazer", "fazem", "estao", "precisa",
    "alguem", "ninguem", "algo", "fiquei", "ficar", "querendo", "solicitado",
    "normal", "exato", "existe", "clico", "clicar", "cliquei", "abrir", "abre",
    "chega", "chegou", "chegar", "caixa", "entrada", "tela", "botao", "site",
    "plataforma", "casa", "olhei", "tomei", "marcou", "atualizou", "mandei",
    # Termos genéricos e verbos/advérbios comuns em relatos de manutenção
    "dando", "soltando", "soltar", "fazendo", "mandando", "saindo", "ficando",
    "passando", "soprando", "descendo", "subindo", "comendo", "pulando", "travou",
    "parou", "caiu", "perdeu", "ta", "esta", "estao", "toda", "hora", "novo",
    "demais", "muito", "meio", "direto", "sozinho", "repente", "jeito", "principal",
    "sala", "turno", "linha", "etapa", "sempre", "fora", "leitura", "duas",
    "vezes", "perto", "alto", "baixo", "grande", "rapido", "devagar",
    "apresenta", "apresentam", "apresentando", "industrial", "industriais",
    "bancada", "tres", "quatro", "cinco", "seis", "sete", "oito", "nove", "dez",
}

_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÿ]+(?:-[a-zA-ZÀ-ÿ]+)?")


def _strip_accents(text: str) -> str:
    """Remove acentos mantendo apenas caracteres ASCII básicos para normalização."""
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


PORTUGUESE_STOPWORDS = {_strip_accents(w.lower()) for w in _RAW_STOPWORDS}

# Mapeamento auxiliar para preservar palavras curtas úteis (ex.: "pix", "app")
_ALLOWED_SHORT_TOKENS = {"pix", "app"}


def _clean_text(value: Any) -> str:
    """Converte um valor qualquer em string limpa para geração de embeddings."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return " ".join(str(value).strip().split())


def _build_token_display_map(texts: Sequence[str]) -> Dict[str, str]:
    """Cria mapa de token sem acento -> grafia acentuada mais frequente no corpus."""
    counts: Dict[str, Counter[str]] = defaultdict(Counter)
    for text in texts:
        for raw_tok in _TOKEN_RE.findall(text.lower()):
            folded = _strip_accents(raw_tok)
            if len(folded) < 3 or (len(folded) == 3 and folded not in _ALLOWED_SHORT_TOKENS and folded in PORTUGUESE_STOPWORDS):
                continue
            counts[folded][raw_tok] += 1
    return {folded: counter.most_common(1)[0][0] for folded, counter in counts.items()}


def _tokenize_pt(text: str) -> List[str]:
    """Tokeniza texto em português retornando termos normalizados sem stopwords."""
    tokens: List[str] = []
    for raw_tok in _TOKEN_RE.findall(text.lower()):
        folded = _strip_accents(raw_tok)
        if folded in PORTUGUESE_STOPWORDS:
            continue
        if len(folded) < 3 and folded not in _ALLOWED_SHORT_TOKENS:
            continue
        tokens.append(folded)
    return tokens


def _is_e5_model(model_name: Optional[str]) -> bool:
    """Identifica se o modelo pertence à família E5 (que exige prefixos query/passage)."""
    return bool(model_name and "e5" in model_name.lower())


def load_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> SentenceTransformer:
    """Carrega o modelo Sentence Transformers escolhido e registra seu nome."""
    model = SentenceTransformer(model_name)
    setattr(model, "_ticket_model_name", model_name)
    return model


def generate_embeddings(
    texts: Sequence[str],
    model: SentenceTransformer,
    normalize: bool = True,
    batch_size: int = 32,
    is_query: bool = False,
    model_name: Optional[str] = None,
) -> np.ndarray:
    """Gera embeddings semânticos float32 para uma lista de mensagens.

    Para modelos da família E5, aplica automaticamente os prefixos
    'passage: ' (documentos da base) ou 'query: ' (consultas / novos chamados).
    """
    cleaned = [_clean_text(t) for t in texts]
    if not cleaned:
        return np.empty((0, 0), dtype=np.float32)

    resolved_name = model_name or getattr(model, "_ticket_model_name", "")
    if _is_e5_model(resolved_name):
        prefix = "query: " if is_query else "passage: "
        cleaned = [f"{prefix}{t}" for t in cleaned]

    embeddings = model.encode(
        cleaned,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
    )
    return np.asarray(embeddings, dtype=np.float32)


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Garante norma L2 = 1 para uso consistente de similaridade de cosseno."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


def _reorder_labels_by_size(labels: np.ndarray) -> np.ndarray:
    """Reindexa os rótulos de cluster para 0..K-1 em ordem decrescente de volume."""
    unique, counts = np.unique(labels, return_counts=True)
    order = sorted(
        zip(unique.tolist(), counts.tolist()),
        key=lambda item: (-item[1], item[0]),
    )
    remap = {old_id: new_id for new_id, (old_id, _) in enumerate(order)}
    return np.array([remap[int(lbl)] for lbl in labels], dtype=int)


def cluster_embeddings(
    embeddings: np.ndarray,
    method: str = "agglomerative",
    n_clusters: Optional[int] = 5,
    distance_threshold: Optional[float] = None,
    random_state: int = 42,
) -> np.ndarray:
    """Agrupa embeddings usando AgglomerativeClustering (cosseno) ou KMeans.

    Parâmetros:
        embeddings: Matriz (N, D) com embeddings normalizados.
        method: "agglomerative" ou "kmeans".
        n_clusters: Quantidade desejada de grupos (ignorado se distance_threshold for usado).
        distance_threshold: Limiar de distância de cosseno (apenas para "agglomerative").
        random_state: Semente para reprodutibilidade no KMeans.
    """
    n_samples = len(embeddings)
    if n_samples == 0:
        return np.array([], dtype=int)
    if n_samples == 1:
        return np.array([0], dtype=int)

    emb_norm = _normalize_rows(np.asarray(embeddings, dtype=np.float32))
    method_key = method.strip().lower()

    if method_key == "kmeans":
        k = 5 if n_clusters is None else int(n_clusters)
        k = max(1, min(k, n_samples))
        if k == 1:
            return np.zeros(n_samples, dtype=int)
        model = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        raw_labels = model.fit_predict(emb_norm)
    elif method_key == "agglomerative":
        if distance_threshold is not None:
            model = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=float(distance_threshold),
                metric="cosine",
                linkage="average",
            )
        else:
            k = 5 if n_clusters is None else int(n_clusters)
            k = max(1, min(k, n_samples))
            if k == 1:
                return np.zeros(n_samples, dtype=int)
            # Em embeddings normalizados (norma L2 = 1), ||u - v||^2 = 2 * (1 - cos(u, v)),
            # logo o linkage Ward minimiza a variância angular evitando clusters de 1 item.
            model = AgglomerativeClustering(
                n_clusters=k,
                metric="euclidean",
                linkage="ward",
            )
        raw_labels = model.fit_predict(emb_norm)
    else:
        raise ValueError(f"Método de clustering desconhecido: {method!r}. Use 'agglomerative' ou 'kmeans'.")

    return _reorder_labels_by_size(np.asarray(raw_labels, dtype=int))


def _format_keyword_for_display(token: str) -> str:
    """Formata uma palavra-chave preservando grafias conhecidas (Pix, E-mail, etc.)."""
    special = {
        "pix": "Pix",
        "e-mail": "E-mail",
        "email": "E-mail",
        "gmail": "Gmail",
        "app": "App",
        "cpf": "CPF",
        "cep": "CEP",
        "url": "URL",
        "login": "Login",
    }
    low = token.lower()
    if low in special:
        return special[low]
    return low.capitalize()


def _format_phrase_for_display(term: str, display_map: Dict[str, str]) -> str:
    """Formata um unigrama ou bigrama preservando acentos e grafias especiais."""
    parts = term.split()
    formatted_parts = [
        _format_keyword_for_display(display_map.get(part, part))
        for part in parts
    ]
    return " ".join(formatted_parts)


def _extract_cluster_keywords(
    texts: Sequence[str],
    labels: np.ndarray,
    top_k_terms: int = 3,
) -> Dict[int, List[str]]:
    """Extrai palavras-chave (unigramas e bigramas) por grupo via c-TF-IDF."""
    display_map = _build_token_display_map(texts)
    grouped_docs: Dict[int, List[str]] = defaultdict(list)
    for text, lbl in zip(texts, labels):
        grouped_docs[int(lbl)].append(_clean_text(text))

    cluster_ids = sorted(grouped_docs.keys())
    cluster_corpora = [" ".join(grouped_docs[cid]) for cid in cluster_ids]

    vectorizer = TfidfVectorizer(
        tokenizer=_tokenize_pt,
        token_pattern=None,
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
    )

    try:
        tfidf_matrix = vectorizer.fit_transform(cluster_corpora)
        feature_names = vectorizer.get_feature_names_out()
    except ValueError:
        return {cid: [] for cid in cluster_ids}

    keywords_by_cluster: Dict[int, List[str]] = {}
    for row_idx, cid in enumerate(cluster_ids):
        row = tfidf_matrix[row_idx].toarray().ravel()
        if not np.any(row > 0):
            keywords_by_cluster[cid] = []
            continue

        top_indices = np.argsort(row)[::-1]
        selected: List[str] = []
        seen_word_stems: set[str] = set()
        for feat_idx in top_indices:
            if row[feat_idx] <= 0:
                break
            folded = str(feature_names[feat_idx])
            words = folded.split()
            word_stems = [w[:6] if len(w) >= 7 else w for w in words]

            # Evita bigrama com duas palavras idênticas ou repetição de termo já escolhido
            if len(word_stems) > len(set(word_stems)):
                continue
            if any(stem in seen_word_stems for stem in word_stems):
                continue

            seen_word_stems.update(word_stems)
            selected.append(_format_phrase_for_display(folded, display_map))
            if len(selected) >= top_k_terms:
                break

        keywords_by_cluster[cid] = selected

    return keywords_by_cluster


def build_cluster_info(
    texts: Sequence[str],
    embeddings: np.ndarray,
    labels: np.ndarray,
    top_k_terms: int = 3,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, np.ndarray]]:
    """Constrói metadados (tema, palavras-chave, frase representativa) e centroides por grupo."""
    emb_norm = _normalize_rows(np.asarray(embeddings, dtype=np.float32))
    keywords_map = _extract_cluster_keywords(texts, labels, top_k_terms=top_k_terms)

    cluster_info: Dict[int, Dict[str, Any]] = {}
    centroids: Dict[int, np.ndarray] = {}

    for cid in sorted(int(c) for c in np.unique(labels)):
        indices = np.where(labels == cid)[0]
        cluster_embs = emb_norm[indices]
        mean_vec = cluster_embs.mean(axis=0, keepdims=True)
        centroid = _normalize_rows(mean_vec)[0]
        centroids[cid] = centroid

        similarities = cluster_embs @ centroid
        best_local_idx = int(np.argmax(similarities))
        rep_text = _clean_text(texts[int(indices[best_local_idx])])
        rep_sim = float(similarities[best_local_idx])

        kws = keywords_map.get(cid, [])
        if kws:
            tema = " · ".join(kws)
        else:
            tema = rep_text[:45] + ("..." if len(rep_text) > 45 else "")

        cluster_info[cid] = {
            "cluster_id": cid,
            "tema_grupo": tema,
            "palavras_chave": kws,
            "frase_representativa": rep_text,
            "similaridade_centroide": rep_sim,
            "quantidade": int(len(indices)),
        }

    return cluster_info, centroids


def compute_metrics(
    embeddings: Optional[np.ndarray],
    labels: np.ndarray,
    cluster_info: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    """Calcula métricas resumidas do agrupamento e distribuição por grupo."""
    total_chamados = int(len(labels))
    unique_labels = sorted(int(c) for c in np.unique(labels)) if total_chamados > 0 else []
    num_grupos = len(unique_labels)

    rows = []
    for cid in unique_labels:
        info = cluster_info[cid]
        qtd = info["quantidade"]
        pct = (qtd / total_chamados * 100.0) if total_chamados > 0 else 0.0
        rows.append(
            {
                "cluster_id": cid,
                "tema_grupo": info["tema_grupo"],
                "quantidade": qtd,
                "percentual": round(pct, 1),
                "palavras_chave": ", ".join(info["palavras_chave"]),
                "frase_representativa": info["frase_representativa"],
            }
        )

    distribuicao = pd.DataFrame(rows)
    if not distribuicao.empty:
        distribuicao = distribuicao.sort_values(
            by=["quantidade", "cluster_id"], ascending=[False, True]
        ).reset_index(drop=True)
        maior = distribuicao.iloc[0]
        maior_grupo_id = int(maior["cluster_id"])
        maior_grupo_tema = str(maior["tema_grupo"])
        maior_grupo_qtd = int(maior["quantidade"])
        maior_grupo_pct = float(maior["percentual"])
    else:
        maior_grupo_id = -1
        maior_grupo_tema = "-"
        maior_grupo_qtd = 0
        maior_grupo_pct = 0.0

    sil_score: Optional[float] = None
    if embeddings is not None and 2 <= num_grupos < total_chamados:
        emb_norm = _normalize_rows(np.asarray(embeddings, dtype=np.float32))
        sil_score = float(silhouette_score(emb_norm, labels, metric="cosine"))

    return {
        "total_chamados": total_chamados,
        "num_grupos": num_grupos,
        "maior_grupo_id": maior_grupo_id,
        "maior_grupo_tema": maior_grupo_tema,
        "maior_grupo_qtd": maior_grupo_qtd,
        "maior_grupo_pct": maior_grupo_pct,
        "silhouette_score": sil_score,
        "distribuicao": distribuicao,
    }


def run_clustering_pipeline(
    df: pd.DataFrame,
    text_column: str,
    model: SentenceTransformer,
    embeddings: Optional[np.ndarray] = None,
    method: str = "agglomerative",
    n_clusters: Optional[int] = 5,
    distance_threshold: Optional[float] = None,
    top_k_terms: int = 3,
) -> Dict[str, Any]:
    """Executa o pipeline completo: embeddings -> clustering -> temas -> métricas."""
    if text_column not in df.columns:
        raise KeyError(f"Coluna de texto '{text_column}' não encontrada no DataFrame.")

    texts = [_clean_text(t) for t in df[text_column].tolist()]
    if embeddings is None:
        embeddings = generate_embeddings(texts, model=model, normalize=True)
    else:
        embeddings = _normalize_rows(np.asarray(embeddings, dtype=np.float32))

    labels = cluster_embeddings(
        embeddings=embeddings,
        method=method,
        n_clusters=n_clusters,
        distance_threshold=distance_threshold,
    )

    cluster_info, centroids = build_cluster_info(
        texts=texts,
        embeddings=embeddings,
        labels=labels,
        top_k_terms=top_k_terms,
    )

    metrics = compute_metrics(
        embeddings=embeddings,
        labels=labels,
        cluster_info=cluster_info,
    )

    df_resultado = df.copy()
    df_resultado["cluster_id"] = labels
    df_resultado["tema_grupo"] = [cluster_info[int(lbl)]["tema_grupo"] for lbl in labels]

    return {
        "df_resultado": df_resultado,
        "embeddings": embeddings,
        "labels": labels,
        "cluster_info": cluster_info,
        "centroids": centroids,
        "metrics": metrics,
    }


def _normalize_team_prototypes(
    team_descriptions: Optional[Dict[str, Any]],
) -> Dict[str, List[str]]:
    """Converte descrições (string ou lista de frases) em lista de protótipos por equipe."""
    source = team_descriptions or DEFAULT_INDUSTRIAL_TEAMS
    normalized: Dict[str, List[str]] = {}
    for team_name, raw_val in source.items():
        if isinstance(raw_val, (list, tuple)):
            protos = [_clean_text(p) for p in raw_val if _clean_text(p)]
        else:
            protos = [_clean_text(p) for p in str(raw_val).splitlines() if _clean_text(p)]
        if protos:
            normalized[str(team_name)] = protos
    return normalized


def _compute_keyword_bonus_matrix(
    texts: Sequence[str],
    teams: Dict[str, List[str]],
    bonus_per_match: float = 0.03,
    max_bonus: float = 0.06,
) -> np.ndarray:
    """Calcula bônus leve e transparente quando termos técnicos da equipe aparecem no texto."""
    team_names = list(teams.keys())
    parsed_terms: List[List[re.Pattern[str]]] = []
    for name in team_names:
        joined_desc = ", ".join(teams[name])
        patterns: List[re.Pattern[str]] = []
        for raw_term in re.split(r"[,;\n]", joined_desc):
            term_norm = _strip_accents(_clean_text(raw_term).lower())
            if len(term_norm) < 3:
                continue
            escaped = re.escape(term_norm)
            patterns.append(re.compile(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"))
        parsed_terms.append(patterns)

    bonus_matrix = np.zeros((len(texts), len(team_names)), dtype=np.float32)
    if bonus_per_match <= 0 or max_bonus <= 0:
        return bonus_matrix

    for row_idx, text in enumerate(texts):
        norm_text = _strip_accents(_clean_text(text).lower())
        for col_idx, patterns in enumerate(parsed_terms):
            hits = sum(1 for pat in patterns if pat.search(norm_text))
            if hits > 0:
                bonus_matrix[row_idx, col_idx] = min(max_bonus, hits * bonus_per_match)
    return bonus_matrix


def _calibrated_confidence(scores_row: np.ndarray, temperature: float = 0.025) -> np.ndarray:
    """Aplica softmax com temperatura fixa (score relativo entre equipes).

    Nota: a temperatura padrão (0.025) não foi ajustada em conjunto independente
    de calibração e não constitui probabilidade estatisticamente calibrada.
    O nome da função é mantido apenas por compatibilidade.
    """
    scaled = (scores_row - np.max(scores_row)) / max(temperature, 1e-6)
    exp_vals = np.exp(np.clip(scaled, -50.0, 0.0))
    return exp_vals / np.sum(exp_vals)


def run_zero_shot_pipeline(
    df: pd.DataFrame,
    text_column: str,
    model: SentenceTransformer,
    team_descriptions: Optional[Dict[str, Any]] = None,
    embeddings: Optional[np.ndarray] = None,
    model_name: Optional[str] = None,
    keyword_bonus: float = 0.0,
    temperature: float = 0.025,
) -> Dict[str, Any]:
    """Classifica chamados em equipes via multi-protótipos conceituais com max-pooling."""
    if text_column not in df.columns:
        raise KeyError(f"Coluna de texto '{text_column}' não encontrada no DataFrame.")

    teams = _normalize_team_prototypes(team_descriptions)
    if not teams:
        raise ValueError("Informe ao menos uma equipe com frases de referência.")

    team_names = list(teams.keys())
    flat_protos: List[str] = []
    team_slices: List[Tuple[int, int]] = []
    for name in team_names:
        start = len(flat_protos)
        for proto in teams[name]:
            flat_protos.append(f"{name}: {proto}")
        team_slices.append((start, len(flat_protos)))

    texts = [_clean_text(t) for t in df[text_column].tolist()]
    if embeddings is None:
        ticket_embs = generate_embeddings(
            texts,
            model=model,
            normalize=True,
            is_query=True,
            model_name=model_name,
        )
    else:
        ticket_embs = _normalize_rows(np.asarray(embeddings, dtype=np.float32))

    proto_embs = generate_embeddings(
        flat_protos,
        model=model,
        normalize=True,
        is_query=False,
        model_name=model_name,
    )

    sim_all = ticket_embs @ proto_embs.T
    # Max-pooling: score de cada equipe é a maior similaridade entre seus protótipos
    sim_matrix = np.column_stack(
        [np.max(sim_all[:, start:end], axis=1) for start, end in team_slices]
    )

    if keyword_bonus > 0:
        bonus_matrix = _compute_keyword_bonus_matrix(texts, teams, bonus_per_match=keyword_bonus)
        combined_scores = sim_matrix + bonus_matrix
    else:
        combined_scores = sim_matrix

    raw_assignments = np.argmax(combined_scores, axis=1)
    best_raw_sims = sim_matrix[np.arange(len(texts)), raw_assignments]

    margins_pp: List[float] = []
    calibrated_pcts: List[float] = []
    for row_idx, best_col in enumerate(raw_assignments):
        row_scores = combined_scores[row_idx]
        sorted_vals = np.sort(row_scores)[::-1]
        margin = float((sorted_vals[0] - sorted_vals[1]) * 100.0) if len(sorted_vals) >= 2 else 100.0
        margins_pp.append(round(margin, 1))
        probs = _calibrated_confidence(row_scores, temperature=temperature)
        calibrated_pcts.append(round(float(probs[best_col] * 100.0), 1))

    counts = Counter(int(idx) for idx in raw_assignments)
    ordered_team_indices = sorted(
        range(len(team_names)),
        key=lambda idx: (-counts.get(idx, 0), idx),
    )
    remap = {old_idx: new_id for new_id, old_idx in enumerate(ordered_team_indices)}
    labels = np.array([remap[int(idx)] for idx in raw_assignments], dtype=int)

    cluster_info: Dict[int, Dict[str, Any]] = {}
    centroids: Dict[int, np.ndarray] = {}

    for old_idx in ordered_team_indices:
        cid = remap[old_idx]
        t_name = team_names[old_idx]
        t_protos = teams[t_name]
        t_desc = " | ".join(t_protos)
        start, end = team_slices[old_idx]
        # Armazena matriz (n_protos, D) para que classify_new_ticket também use max-pooling
        centroids[cid] = proto_embs[start:end]

        indices = np.where(labels == cid)[0]
        if len(indices) > 0:
            team_ticket_sims = sim_matrix[indices, old_idx]
            best_local = int(np.argmax(team_ticket_sims))
            rep_text = texts[int(indices[best_local])]
            rep_sim = float(team_ticket_sims[best_local])
        else:
            rep_text = f"Sem chamados atribuídos ({t_protos[0]})"
            rep_sim = 0.0

        cluster_info[cid] = {
            "cluster_id": cid,
            "tema_grupo": t_name,
            "palavras_chave": [f"{len(t_protos)} protótipos conceituais"],
            "frase_representativa": rep_text,
            "similaridade_centroide": rep_sim,
            "quantidade": int(len(indices)),
            "descricao_referencia": t_desc,
        }

    metrics = compute_metrics(
        embeddings=ticket_embs,
        labels=labels,
        cluster_info=cluster_info,
    )
    metrics["margem_media_pp"] = round(float(np.mean(margins_pp)), 1) if margins_pp else 0.0

    df_resultado = df.copy()
    df_resultado["cluster_id"] = labels
    df_resultado["tema_grupo"] = [cluster_info[int(lbl)]["tema_grupo"] for lbl in labels]
    df_resultado["similaridade_equipe"] = [
        round(float(np.clip(s, 0.0, 1.0) * 100.0), 1) for s in best_raw_sims
    ]
    df_resultado["margem_confianca_pp"] = margins_pp
    df_resultado["confianca_calibrada"] = calibrated_pcts

    return {
        "df_resultado": df_resultado,
        "embeddings": ticket_embs,
        "labels": labels,
        "cluster_info": cluster_info,
        "centroids": centroids,
        "metrics": metrics,
    }


def run_supervised_pipeline(
    df: pd.DataFrame,
    text_column: str,
    train_df: pd.DataFrame,
    train_text_column: str,
    train_label_column: str,
    model: SentenceTransformer,
    embeddings: Optional[np.ndarray] = None,
    train_embeddings: Optional[np.ndarray] = None,
    model_name: Optional[str] = None,
    C: float = 5.0,
) -> Dict[str, Any]:
    """Treina LogisticRegression sobre embeddings congelados e classifica a base alvo."""
    if text_column not in df.columns:
        raise KeyError(f"Coluna de texto '{text_column}' não encontrada no DataFrame alvo.")
    if train_text_column not in train_df.columns:
        raise KeyError(f"Coluna de texto '{train_text_column}' não encontrada no DataFrame de treino.")
    if train_label_column not in train_df.columns:
        raise KeyError(f"Coluna de rótulo '{train_label_column}' não encontrada no DataFrame de treino.")

    clean_train = train_df.dropna(subset=[train_text_column, train_label_column]).copy()
    clean_train[train_text_column] = clean_train[train_text_column].map(_clean_text)
    clean_train[train_label_column] = clean_train[train_label_column].map(_clean_text)
    clean_train = clean_train[
        (clean_train[train_text_column] != "") & (clean_train[train_label_column] != "")
    ].reset_index(drop=True)

    unique_classes = clean_train[train_label_column].unique().tolist()
    if len(unique_classes) < 2:
        raise ValueError("São necessárias pelo menos 2 equipes distintas no conjunto de treino.")

    train_texts = clean_train[train_text_column].tolist()
    y_train = clean_train[train_label_column].tolist()

    if train_embeddings is None:
        X_train = generate_embeddings(
            train_texts,
            model=model,
            normalize=True,
            is_query=False,
            model_name=model_name,
        )
    else:
        X_train = _normalize_rows(np.asarray(train_embeddings, dtype=np.float32))

    clf = LogisticRegression(
        C=C,
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )
    clf.fit(X_train, y_train)

    target_texts = [_clean_text(t) for t in df[text_column].tolist()]
    if embeddings is None:
        X_target = generate_embeddings(
            target_texts,
            model=model,
            normalize=True,
            is_query=False,
            model_name=model_name,
        )
    else:
        X_target = _normalize_rows(np.asarray(embeddings, dtype=np.float32))

    probs_matrix = clf.predict_proba(X_target)
    class_names = [str(cls) for cls in clf.classes_]
    raw_assignments = np.argmax(probs_matrix, axis=1)

    confidences_pct: List[float] = []
    margins_pp: List[float] = []
    for row_idx in range(len(target_texts)):
        sorted_probs = np.sort(probs_matrix[row_idx])[::-1]
        top1 = float(sorted_probs[0])
        top2 = float(sorted_probs[1]) if len(sorted_probs) >= 2 else 0.0
        confidences_pct.append(round(top1 * 100.0, 1))
        margins_pp.append(round((top1 - top2) * 100.0, 1))

    counts = Counter(int(idx) for idx in raw_assignments)
    ordered_class_indices = sorted(
        range(len(class_names)),
        key=lambda idx: (-counts.get(idx, 0), idx),
    )
    remap = {old_idx: new_id for new_id, old_idx in enumerate(ordered_class_indices)}
    labels = np.array([remap[int(idx)] for idx in raw_assignments], dtype=int)

    cluster_info: Dict[int, Dict[str, Any]] = {}
    for old_idx in ordered_class_indices:
        cid = remap[old_idx]
        cls_name = class_names[old_idx]
        indices = np.where(labels == cid)[0]
        if len(indices) > 0:
            cls_probs = probs_matrix[indices, old_idx]
            best_local = int(np.argmax(cls_probs))
            rep_text = target_texts[int(indices[best_local])]
            rep_sim = float(cls_probs[best_local])
        else:
            rep_text = f"Sem chamados atribuídos ({cls_name})"
            rep_sim = 0.0

        n_train_cls = sum(1 for lbl in y_train if lbl == cls_name)
        cluster_info[cid] = {
            "cluster_id": cid,
            "tema_grupo": cls_name,
            "palavras_chave": [f"LogisticRegression ({n_train_cls} exemplos de treino)"],
            "frase_representativa": rep_text,
            "similaridade_centroide": rep_sim,
            "quantidade": int(len(indices)),
        }

    metrics = compute_metrics(
        embeddings=X_target,
        labels=labels,
        cluster_info=cluster_info,
    )
    metrics["margem_media_pp"] = round(float(np.mean(margins_pp)), 1) if margins_pp else 0.0
    metrics["treino_total"] = len(clean_train)
    metrics["treino_classes"] = len(class_names)

    df_resultado = df.copy()
    df_resultado["cluster_id"] = labels
    df_resultado["tema_grupo"] = [cluster_info[int(lbl)]["tema_grupo"] for lbl in labels]
    df_resultado["confianca_calibrada"] = confidences_pct
    df_resultado["margem_confianca_pp"] = margins_pp

    return {
        "df_resultado": df_resultado,
        "embeddings": X_target,
        "labels": labels,
        "cluster_info": cluster_info,
        "centroids": {},
        "classifier": clf,
        "metrics": metrics,
    }


def classify_new_ticket_supervised(
    text: str,
    model: SentenceTransformer,
    classifier: LogisticRegression,
    cluster_info: Dict[int, Dict[str, Any]],
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Classifica um novo chamado usando o modelo LogisticRegression treinado."""
    cleaned = _clean_text(text)
    if not cleaned:
        raise ValueError("O texto do novo chamado não pode estar vazio.")

    emb = generate_embeddings(
        [cleaned],
        model=model,
        normalize=True,
        is_query=False,
        model_name=model_name,
    )
    probs = classifier.predict_proba(emb)[0]
    name_to_info = {info["tema_grupo"]: info for info in cluster_info.values()}

    ranking: List[Dict[str, Any]] = []
    for cls_name, prob in zip(classifier.classes_, probs):
        cls_str = str(cls_name)
        info = name_to_info[cls_str]
        p = float(prob)
        pct = round(p * 100.0, 1)
        ranking.append(
            {
                "cluster_id": int(info["cluster_id"]),
                "tema_grupo": cls_str,
                "similaridade": p,
                "score_final": p,
                "percentual_similaridade": pct,
                "confianca_calibrada": pct,
                "frase_representativa": info["frase_representativa"],
                "quantidade": info["quantidade"],
            }
        )

    ranking.sort(key=lambda item: item["score_final"], reverse=True)
    best = ranking[0]
    margin_pp = (
        round((ranking[0]["score_final"] - ranking[1]["score_final"]) * 100.0, 1)
        if len(ranking) >= 2
        else 100.0
    )
    best["margem_confianca_pp"] = margin_pp
    return {
        "texto": cleaned,
        "melhor_grupo": best,
        "margem_confianca_pp": margin_pp,
        "ranking": ranking,
    }


def classify_new_ticket(
    text: str,
    model: SentenceTransformer,
    centroids: Dict[int, np.ndarray],
    cluster_info: Dict[int, Dict[str, Any]],
    model_name: Optional[str] = None,
    keyword_bonus: float = 0.0,
    temperature: float = 0.025,
) -> Dict[str, Any]:
    """Classifica um novo chamado comparando seu embedding aos centroides ou protótipos dos grupos."""
    cleaned = _clean_text(text)
    if not cleaned:
        raise ValueError("O texto do novo chamado não pode estar vazio.")
    if not centroids:
        raise ValueError("Nenhum grupo disponível para classificação.")

    query_emb = generate_embeddings(
        [cleaned],
        model=model,
        normalize=True,
        is_query=True,
        model_name=model_name,
    )[0]

    cids = list(centroids.keys())
    raw_sims_list: List[float] = []
    for cid in cids:
        target = np.asarray(centroids[cid], dtype=np.float32)
        if target.ndim == 2:
            raw_sims_list.append(float(np.max(target @ query_emb)))
        else:
            raw_sims_list.append(float(np.dot(query_emb, target)))
    raw_sims = np.array(raw_sims_list, dtype=np.float32)

    if keyword_bonus > 0:
        ref_map = {
            str(cid): [str(cluster_info[cid].get("descricao_referencia", ""))]
            for cid in cids
        }
        bonus = _compute_keyword_bonus_matrix([cleaned], ref_map, bonus_per_match=keyword_bonus)[0]
    else:
        bonus = np.zeros(len(cids), dtype=np.float32)

    scores = raw_sims + bonus
    probs = _calibrated_confidence(scores, temperature=temperature)

    ranking: List[Dict[str, Any]] = []
    for idx, cid in enumerate(cids):
        raw_sim = float(raw_sims[idx])
        pct = float(np.clip(raw_sim, 0.0, 1.0) * 100.0)
        info = cluster_info[cid]
        ranking.append(
            {
                "cluster_id": int(cid),
                "tema_grupo": info["tema_grupo"],
                "similaridade": raw_sim,
                "score_final": float(scores[idx]),
                "percentual_similaridade": round(pct, 1),
                "confianca_calibrada": round(float(probs[idx] * 100.0), 1),
                "frase_representativa": info["frase_representativa"],
                "quantidade": info["quantidade"],
            }
        )

    ranking.sort(key=lambda item: item["score_final"], reverse=True)
    best = ranking[0]
    margin_pp = (
        round((ranking[0]["score_final"] - ranking[1]["score_final"]) * 100.0, 1)
        if len(ranking) >= 2
        else 100.0
    )
    best["margem_confianca_pp"] = margin_pp
    return {
        "texto": cleaned,
        "melhor_grupo": best,
        "margem_confianca_pp": margin_pp,
        "ranking": ranking,
    }


def _print_cli_summary() -> None:
    """Executa teste ponta a ponta no dataset de exemplo via linha de comando."""
    dataset_path = Path(__file__).resolve().parent / "data" / "chamados.csv"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset de exemplo não encontrado em: {dataset_path}")

    print(f"Carregando dataset: {dataset_path}")
    df = pd.read_csv(dataset_path)
    print(f"Total de linhas carregadas: {len(df)}")

    print(f"Carregando modelo: {DEFAULT_MODEL_NAME}")
    model = load_embedding_model(DEFAULT_MODEL_NAME)

    result = run_clustering_pipeline(
        df=df,
        text_column="mensagem",
        model=model,
        method="agglomerative",
        n_clusters=5,
        top_k_terms=3,
    )

    metrics = result["metrics"]
    print("\n=== RESUMO DA TRIAGEM ===")
    print(f"Total de chamados : {metrics['total_chamados']}")
    print(f"Número de grupos  : {metrics['num_grupos']}")
    print(
        f"Maior grupo       : Grupo {metrics['maior_grupo_id']} - "
        f"{metrics['maior_grupo_tema']} "
        f"({metrics['maior_grupo_qtd']} chamados / {metrics['maior_grupo_pct']:.1f}%)"
    )
    if metrics["silhouette_score"] is not None:
        print(f"Silhouette Score  : {metrics['silhouette_score']:.4f}")
    else:
        print("Silhouette Score  : N/A")

    print("\n=== GRUPOS ENCONTRADOS ===")
    df_res = result["df_resultado"]
    for _, row in metrics["distribuicao"].iterrows():
        cid = int(row["cluster_id"])
        info = result["cluster_info"][cid]
        print(
            f"\n[Grupo {cid}] {row['tema_grupo']} "
            f"({row['quantidade']} chamados | {row['percentual']:.1f}%)"
        )
        print(f"  Palavras-chave       : {row['palavras_chave']}")
        print(f"  Mais representativo  : {info['frase_representativa']}")
        amostras = df_res[df_res["cluster_id"] == cid][["id", "mensagem"]]
        for _, item in amostras.iterrows():
            print(f"    - {item['id']}: {item['mensagem']}")

    print("\n=== TESTE DE NOVOS CHAMADOS ===")
    novos = [
        "Perdi minha senha e o link não chega no meu e-mail",
        "Paguei o boleto ontem e ainda não confirmaram o pagamento",
        "Meu pacote está atrasado e o rastreio não anda",
        "O site trava demais e dá erro ao carregar",
        "Quero cancelar meu pedido e receber reembolso",
    ]
    for texto in novos:
        pred = classify_new_ticket(
            text=texto,
            model=model,
            centroids=result["centroids"],
            cluster_info=result["cluster_info"],
        )
        best = pred["melhor_grupo"]
        print(
            f"  '{texto}' -> Grupo {best['cluster_id']} "
            f"({best['tema_grupo']}) | Similaridade: {best['percentual_similaridade']:.1f}%"
        )


if __name__ == "__main__":
    _print_cli_summary()
