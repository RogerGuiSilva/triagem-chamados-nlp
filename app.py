"""Interface web em Streamlit para Triagem e Agrupamento Inteligente de Chamados."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Optional

import altair as alt
import pandas as pd
import streamlit as st

from clustering import (
    AVAILABLE_MODELS,
    DEFAULT_INDUSTRIAL_TEAMS,
    DEFAULT_MODEL_NAME,
    classify_new_ticket,
    classify_new_ticket_supervised,
    generate_embeddings,
    load_embedding_model,
    run_clustering_pipeline,
    run_supervised_pipeline,
    run_zero_shot_pipeline,
)

PROJECT_DIR = Path(__file__).resolve().parent
SAMPLE_DATA_PATH = PROJECT_DIR / "data" / "chamados.csv"
_INDUSTRIAL_AREAS = ["Elétrica", "Mecânica", "Automação/CLP", "Hidráulica/Pneumática", "Predial/Utilidades"]
_INDUSTRIAL_EXPECTED_COLS = {"id", "descricao"}
_INDUSTRIAL_DATASET_SHA256 = {
    # SHA-256 normalizado com fins de linha LF (compatível entre Windows/CRLF e Linux/LF).
    "chamados_industriais_v2.csv": "d330358b65e8cb805a5b0db539e285fc2dbe4d102e0095e85e3bb4d498972ba1",
    "chamados_industriais_v3.csv": "946d8bfb68210bd695301f2a1881f1460534470620d043b36055b2832d52b976",
}

st.set_page_config(
    page_title="Triagem Inteligente de Chamados",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilo leve para melhorar hierarquia visual sem conflitar com tema claro/escuro
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
    }
    div[data-testid="stMetric"] {
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 10px;
        padding: 0.85rem 1rem;
    }
    .rep-quote {
        border-left: 3px solid #4F8BF9;
        padding: 0.45rem 0.85rem;
        margin: 0.4rem 0 0.8rem 0;
        font-style: italic;
        background-color: rgba(79, 139, 249, 0.08);
        border-radius: 0 6px 6px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Carregando modelo de linguagem (primeira execução pode levar alguns segundos)...")
def get_model(model_name: str = DEFAULT_MODEL_NAME):
    """Mantém o modelo Sentence Transformers em cache entre interações."""
    return load_embedding_model(model_name)


def _assign_positional_industrial_labels(df_part: pd.DataFrame, fname: str) -> pd.DataFrame:
    """Atribui rótulos por posição (10 exemplos/equipe) apenas para CSVs originais validados.

    Nota: os arquivos v2 e v3 não possuem coluna 'equipe'. Validar a quantidade de linhas
    isoladamente não garante a ordem correta; por isso também conferimos colunas esperadas
    e o SHA-256 do arquivo original antes da atribuição posicional.
    """
    if "equipe" in df_part.columns:
        return df_part
    if not _INDUSTRIAL_EXPECTED_COLS.issubset(df_part.columns):
        raise ValueError(f"Estrutura inesperada em {fname}: colunas esperadas {sorted(_INDUSTRIAL_EXPECTED_COLS)}.")
    if len(df_part) != 50:
        raise ValueError(f"Quantidade inesperada de linhas em {fname}: {len(df_part)} (esperado: 50).")
    out = df_part.copy()
    out["equipe"] = [_INDUSTRIAL_AREAS[i // 10] for i in range(50)]
    return out


@st.cache_data(show_spinner=False)
def load_preloaded_industrial_train() -> Optional[pd.DataFrame]:
    """Carrega v2 + v3 combinados caso existam e passem na validação de integridade."""
    frames: list[pd.DataFrame] = []
    for fname in ("chamados_industriais_v2.csv", "chamados_industriais_v3.csv"):
        for base in (PROJECT_DIR, PROJECT_DIR / "data"):
            fpath = base / fname
            if fpath.exists():
                expected_hash = _INDUSTRIAL_DATASET_SHA256.get(fname)
                normalized_bytes = fpath.read_bytes().replace(b"\r\n", b"\n")
                actual_hash = hashlib.sha256(normalized_bytes).hexdigest()
                if expected_hash and actual_hash != expected_hash:
                    raise ValueError(
                        f"Hash SHA-256 divergente em {fname}: atribuição posicional de rótulos abortada."
                    )
                df_part = pd.read_csv(fpath)
                frames.append(_assign_positional_industrial_labels(df_part, fname))
                break
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


@st.cache_data(show_spinner=False)
def read_csv_bytes(file_bytes: bytes) -> pd.DataFrame:
    """Lê um CSV enviado pelo usuário detectando encoding e separador comuns no Brasil."""
    last_error: Optional[Exception] = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1", "cp1252"):
        try:
            text = file_bytes.decode(encoding)
            sample_line = text.splitlines()[0] if text.splitlines() else ""
            sep = ";" if sample_line.count(";") > sample_line.count(",") else ","
            df = pd.read_csv(io.StringIO(text), sep=sep)
            if df.shape[1] >= 1:
                return df
        except Exception as exc:  # pragma: no cover - fallback defensivo
            last_error = exc
    raise ValueError(f"Não foi possível ler o arquivo CSV: {last_error}")


@st.cache_data(show_spinner=False)
def load_sample_data() -> pd.DataFrame:
    """Carrega o dataset de exemplo data/chamados.csv."""
    return pd.read_csv(SAMPLE_DATA_PATH)


@st.cache_data(show_spinner="Gerando embeddings semânticos dos chamados...")
def get_cached_embeddings(
    texts: tuple[str, ...],
    model_name: str = DEFAULT_MODEL_NAME,
    is_query: bool = False,
):
    """Calcula e faz cache dos embeddings para evitar reprocessar ao mover o slider."""
    model = get_model(model_name)
    return generate_embeddings(
        list(texts),
        model=model,
        normalize=True,
        is_query=is_query,
        model_name=model_name,
    )


def _guess_text_column(columns: list[str]) -> int:
    """Tenta sugerir automaticamente a coluna que contém o texto do chamado."""
    candidates = ("mensagem", "descricao", "descrição", "texto", "chamado", "ticket", "assunto", "relato")
    for idx, col in enumerate(columns):
        if col.strip().lower() in candidates:
            return idx
    return 0


def _guess_id_column(columns: list[str]) -> int:
    """Tenta sugerir automaticamente a coluna de identificador do chamado."""
    candidates = ("id", "chamado_id", "ticket_id", "codigo", "código", "protocolo", "numero", "número")
    for idx, col in enumerate(columns):
        if col.strip().lower() in candidates:
            return idx + 1  # +1 pois a opção 0 é "(Usar índice)"
    return 0


def _dataset_signature(df: pd.DataFrame, text_col: str) -> str:
    """Gera assinatura estável do dataset atual para controle de sessão."""
    payload = "|".join(df[text_col].fillna("").astype(str).tolist()).encode("utf-8")
    return hashlib.md5(payload).hexdigest()[:12]


def _render_distribution_chart(dist_df: pd.DataFrame) -> None:
    """Renderiza gráfico de barras com Altair mostrando volume por grupo."""
    chart_df = dist_df.copy()
    chart_df["label"] = chart_df.apply(
        lambda r: f"G{int(r['cluster_id'])} · {r['tema_grupo']}",
        axis=1,
    )

    chart = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color="#4F8BF9")
        .encode(
            x=alt.X("quantidade:Q", title="Quantidade de chamados", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
            tooltip=[
                alt.Tooltip("cluster_id:Q", title="ID do Grupo"),
                alt.Tooltip("tema_grupo:N", title="Tema"),
                alt.Tooltip("quantidade:Q", title="Chamados"),
                alt.Tooltip("percentual:Q", title="Percentual (%)", format=".1f"),
                alt.Tooltip("palavras_chave:N", title="Palavras-chave"),
            ],
        )
        .properties(height=max(240, min(520, len(chart_df) * 46)))
    )

    text_labels = (
        alt.Chart(chart_df)
        .mark_text(align="left", baseline="middle", dx=6, fontSize=12)
        .encode(
            x=alt.X("quantidade:Q"),
            y=alt.Y("label:N", sort="-x"),
            text=alt.Text("quantidade:Q"),
        )
    )

    st.altair_chart(chart + text_labels, use_container_width=True)


def main() -> None:
    st.title("🎫 Triagem e Agrupamento Inteligente de Chamados")
    st.caption(
        "Agrupe ou classifique tickets de suporte por **similaridade semântica** usando "
        "`Sentence Transformers` e `scikit-learn`, identificando os problemas mais recorrentes "
        "mesmo quando descritos com palavras diferentes."
    )

    # ------------------------- SIDEBAR -------------------------
    with st.sidebar:
        st.header("Configurações da Triagem")

        fonte = st.radio(
            "Fonte dos dados",
            options=["Dataset de exemplo (data/chamados.csv)", "Fazer upload de CSV próprio"],
            index=0,
        )

        df_input: Optional[pd.DataFrame] = None
        if fonte.startswith("Dataset"):
            if not SAMPLE_DATA_PATH.exists():
                st.error(f"Arquivo de exemplo não encontrado em `{SAMPLE_DATA_PATH}`.")
                st.stop()
            df_input = load_sample_data()
            st.caption(f"📄 `{SAMPLE_DATA_PATH.name}` carregado ({len(df_input)} chamados).")
        else:
            uploaded = st.file_uploader(
                "Envie um arquivo CSV",
                type=["csv"],
                help="Aceita separador ',' ou ';' e codificação UTF-8 ou Latin-1.",
            )
            if uploaded is not None:
                try:
                    df_input = read_csv_bytes(uploaded.getvalue())
                    st.success(f"Arquivo carregado: {len(df_input)} linhas × {len(df_input.columns)} colunas.")
                except Exception as exc:
                    st.error(str(exc))
                    st.stop()
            else:
                st.info("Envie um arquivo `.csv` ou volte para o dataset de exemplo.")
                st.stop()

        columns = list(df_input.columns)
        text_col = st.selectbox(
            "Coluna com o texto do chamado",
            options=columns,
            index=_guess_text_column(columns),
        )
        id_options = ["(Usar índice da linha)"] + columns
        id_col_choice = st.selectbox(
            "Coluna de ID (opcional)",
            options=id_options,
            index=_guess_id_column(columns),
        )
        id_col = None if id_col_choice == "(Usar índice da linha)" else id_col_choice

        st.divider()

        triagem_modo = st.radio(
            "Modo de triagem",
            options=[
                "Clustering Automático (não supervisionado)",
                "Classificação por Equipes (Zero-Shot Multi-Protótipos)",
                "Classificador Supervisionado (Few-Shot / LogisticRegression)",
            ],
            index=0,
        )
        is_zero_shot = triagem_modo.startswith("Classificação por Equipes")
        is_supervised = triagem_modo.startswith("Classificador Supervisionado")

        model_name = st.selectbox(
            "Modelo de embeddings",
            options=AVAILABLE_MODELS,
            index=0,
            help="intfloat/multilingual-e5-small usa prefixos 'passage:'/'query:' e lida melhor com termos técnicos em português.",
        )

        metodo_label = "AgglomerativeClustering (Cosseno / Ward)"
        metodo = "agglomerative"
        n_clusters: Optional[int] = 5
        distance_threshold: Optional[float] = None
        top_k_terms = 3
        team_descriptions = {k: list(v) for k, v in DEFAULT_INDUSTRIAL_TEAMS.items()}
        use_keyword_bonus = False
        train_df: Optional[pd.DataFrame] = None
        train_text_col = "descricao"
        train_label_col = "equipe"
        train_sig = ""

        if is_supervised:
            preloaded_train = load_preloaded_industrial_train()
            train_options = (
                ["Exemplo pré-carregado (v2 + v3)", "Fazer upload de CSV rotulado"]
                if preloaded_train is not None
                else ["Fazer upload de CSV rotulado"]
            )
            train_source = st.radio("Base de treino rotulada", options=train_options, index=0)
            if train_source.startswith("Exemplo"):
                train_df = preloaded_train
                st.caption(f"📚 `{len(train_df)}` chamados rotulados carregados (`v2 + v3`).")
            else:
                up_train = st.file_uploader(
                    "Envie CSV de treino (texto + equipe)",
                    type=["csv"],
                    key="train_csv_uploader",
                )
                if up_train is not None:
                    try:
                        train_df = read_csv_bytes(up_train.getvalue())
                        st.success(f"Treino: {len(train_df)} linhas.")
                    except Exception as exc:
                        st.error(str(exc))
                        st.stop()
                else:
                    st.info("Envie um CSV rotulado para treinar a LogisticRegression.")
                    st.stop()

            train_cols = list(train_df.columns)
            train_text_col = st.selectbox(
                "Coluna de texto (treino)",
                options=train_cols,
                index=_guess_text_column(train_cols),
            )
            default_lbl_idx = next(
                (i for i, col in enumerate(train_cols) if col.lower() in ("equipe", "categoria", "area", "área", "grupo", "label")),
                len(train_cols) - 1,
            )
            train_label_col = st.selectbox(
                "Coluna de equipe/categoria (treino)",
                options=train_cols,
                index=default_lbl_idx,
            )
            train_sig = _dataset_signature(train_df, train_text_col) + ":" + train_label_col

        elif is_zero_shot:
            use_keyword_bonus = st.checkbox(
                "Bônus leve por termos técnicos (opcional)",
                value=False,
                help="Desativado por padrão. Soma +3 p.p. por termo literal encontrado (máx. +6 p.p.).",
            )
            with st.expander("Protótipos conceituais das equipes (1 por linha)", expanded=False):
                st.caption("Cada linha funciona como um protótipo conceitual (max-pooling).")
                for team_name, default_protos in DEFAULT_INDUSTRIAL_TEAMS.items():
                    raw_text = st.text_area(
                        team_name,
                        value="\n".join(default_protos),
                        height=95,
                    )
                    team_descriptions[team_name] = [
                        ln.strip() for ln in raw_text.splitlines() if ln.strip()
                    ]
        else:
            metodo_label = st.selectbox(
                "Algoritmo de agrupamento",
                options=["AgglomerativeClustering (Cosseno / Ward)", "KMeans"],
                index=0,
                help="Com número fixo de grupos, o Agglomerative usa Ward sobre vetores normalizados (evitando grupos de 1 item). Com limiar de distância, usa distância de cosseno.",
            )
            metodo = "agglomerative" if metodo_label.startswith("Agglomerative") else "kmeans"

            max_clusters = max(2, min(15, len(df_input) - 1)) if len(df_input) > 2 else 2
            default_k = min(5, max_clusters)
            n_clusters = default_k

            if metodo == "agglomerative":
                modo = st.radio(
                    "Critério de agrupamento",
                    options=["Número fixo de grupos", "Limiar de distância (cosseno)"],
                    index=0,
                )
                if modo == "Número fixo de grupos":
                    n_clusters = st.slider(
                        "Quantidade de grupos",
                        min_value=2,
                        max_value=max_clusters,
                        value=default_k,
                        step=1,
                    )
                else:
                    n_clusters = None
                    distance_threshold = st.slider(
                        "Limiar de distância de cosseno",
                        min_value=0.15,
                        max_value=0.85,
                        value=0.50,
                        step=0.05,
                        help="Valores menores criam mais grupos (mais rígidos). Valores maiores agrupam mensagens mais distantes.",
                    )
            else:
                n_clusters = st.slider(
                    "Quantidade de grupos",
                    min_value=2,
                    max_value=max_clusters,
                    value=default_k,
                    step=1,
                )

            top_k_terms = st.slider(
                "Palavras-chave por tema",
                min_value=2,
                max_value=4,
                value=3,
                step=1,
            )
        executar = st.button("Executar / Recalcular Triagem", type="primary", use_container_width=True)

        st.divider()
        st.caption(f"Modelo ativo: `{model_name}`")

    # ------------------------- EXECUÇÃO -------------------------
    valid_df = df_input.dropna(subset=[text_col]).copy()
    valid_df = valid_df[valid_df[text_col].astype(str).str.strip() != ""].reset_index(drop=True)

    if len(valid_df) < 2:
        st.warning("São necessários pelo menos 2 chamados com texto válido para realizar o agrupamento.")
        st.stop()

    sig = _dataset_signature(valid_df, text_col)
    teams_key = tuple((k, tuple(v)) for k, v in sorted(team_descriptions.items())) if is_zero_shot else ()
    kw_bonus_val = 0.03 if (is_zero_shot and use_keyword_bonus) else 0.0
    active_key = (
        sig,
        text_col,
        id_col,
        model_name,
        triagem_modo,
        metodo,
        n_clusters,
        distance_threshold,
        top_k_terms,
        teams_key,
        kw_bonus_val,
        train_sig,
    )

    # Executa automaticamente na primeira carga ou quando o usuário trocar o dataset/coluna/modelo/modo ou clicar no botão
    should_run = (
        executar
        or "clustering_result" not in st.session_state
        or st.session_state.get("dataset_sig") != sig
        or st.session_state.get("text_col") != text_col
        or st.session_state.get("active_model") != model_name
        or st.session_state.get("active_mode") != triagem_modo
    )

    if should_run:
        texts_tuple = tuple(valid_df[text_col].astype(str).tolist())
        model = get_model(model_name)
        embeddings = get_cached_embeddings(
            texts_tuple,
            model_name=model_name,
            is_query=is_zero_shot,
        )

        if is_supervised:
            assert train_df is not None
            train_texts_tuple = tuple(train_df[train_text_col].fillna("").astype(str).tolist())
            train_embeddings = get_cached_embeddings(
                train_texts_tuple,
                model_name=model_name,
                is_query=False,
            )
            result = run_supervised_pipeline(
                df=valid_df,
                text_column=text_col,
                train_df=train_df,
                train_text_column=train_text_col,
                train_label_column=train_label_col,
                model=model,
                embeddings=embeddings,
                train_embeddings=train_embeddings,
                model_name=model_name,
            )
        elif is_zero_shot:
            result = run_zero_shot_pipeline(
                df=valid_df,
                text_column=text_col,
                model=model,
                team_descriptions=team_descriptions,
                embeddings=embeddings,
                model_name=model_name,
                keyword_bonus=kw_bonus_val,
            )
        else:
            result = run_clustering_pipeline(
                df=valid_df,
                text_column=text_col,
                model=model,
                embeddings=embeddings,
                method=metodo,
                n_clusters=n_clusters,
                distance_threshold=distance_threshold,
                top_k_terms=top_k_terms,
            )
        st.session_state["clustering_result"] = result
        st.session_state["dataset_sig"] = sig
        st.session_state["text_col"] = text_col
        st.session_state["active_model"] = model_name
        st.session_state["active_mode"] = triagem_modo
        st.session_state["active_key"] = active_key

    result = st.session_state["clustering_result"]
    metrics = result["metrics"]
    dist_df = metrics["distribuicao"]
    df_resultado = result["df_resultado"]
    cluster_info = result["cluster_info"]
    centroids = result["centroids"]

    if st.session_state.get("active_key") != active_key:
        st.info(
            "Os parâmetros na barra lateral foram alterados. "
            "Clique em **Executar / Recalcular Triagem** para atualizar os grupos."
        )

    # ------------------------- MÉTRICAS PRINCIPAIS -------------------------
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total de Chamados", metrics["total_chamados"])
    with col2:
        st.metric("Grupos Identificados", metrics["num_grupos"])
    with col3:
        st.metric(
            "Maior Grupo Recorrente",
            f"Grupo {metrics['maior_grupo_id']} ({metrics['maior_grupo_qtd']})",
            delta=f"{metrics['maior_grupo_pct']:.1f}% · {metrics['maior_grupo_tema']}",
            delta_color="off",
        )
    with col4:
        if (is_zero_shot or is_supervised) and "margem_media_pp" in metrics:
            st.metric(
                "Margem Média (1ª vs 2ª)",
                f"+{metrics['margem_media_pp']:.1f} p.p.",
                help="Diferença média entre a 1ª e a 2ª equipe mais provável. Quanto maior, mais nítida a separação.",
            )
        else:
            sil = metrics["silhouette_score"]
            st.metric(
                "Silhouette Score",
                f"{sil:.3f}" if sil is not None else "N/A",
                help="Mede o quão bem separados e coesos estão os grupos (varia de -1 a +1; quanto maior, melhor).",
            )

    st.divider()

    # ------------------------- GRÁFICO + TABELA RESUMO -------------------------
    st.subheader("📊 Distribuição de Chamados por Grupo")
    col_chart, col_summary = st.columns([3, 2], gap="large")
    with col_chart:
        _render_distribution_chart(dist_df)
    with col_summary:
        resumo_view = dist_df[["cluster_id", "tema_grupo", "quantidade", "percentual"]].rename(
            columns={
                "cluster_id": "Grupo",
                "tema_grupo": "Tema Gerado",
                "quantidade": "Chamados",
                "percentual": "%",
            }
        )
        st.dataframe(resumo_view, use_container_width=True, hide_index=True)

    st.divider()

    # ------------------------- TESTE RÁPIDO -------------------------
    st.subheader("🧪 Testar Novo Chamado")
    st.write(
        "Digite uma mensagem inédita para descobrir em tempo real a qual grupo existente "
        "ela mais se aproxima (similaridade de cosseno)."
    )

    exemplos = [
        "Perdi minha senha e o link não chega no meu e-mail",
        "Paguei via Pix e até agora não liberou meu pedido",
        "O site congela toda hora e não abre a página",
        "Meu pedido tá atrasado, cadê o rastreio?",
        "Quero cancelar a compra e pedir estorno",
    ]
    st.caption("Sugestões rápidas para copiar ou testar: " + " | ".join(f"*\"{e}\"*" for e in exemplos[:3]))

    novo_texto = st.text_input(
        "Mensagem do novo chamado",
        placeholder='Ex.: "Não chegou o e-mail pra resetar minha senha"',
        label_visibility="collapsed",
    )
    if st.button("Identificar Grupo Mais Parecido", use_container_width=False) or novo_texto.strip():
        if novo_texto.strip():
            model = get_model(model_name)
            if is_supervised and "classifier" in result:
                pred = classify_new_ticket_supervised(
                    text=novo_texto,
                    model=model,
                    classifier=result["classifier"],
                    cluster_info=cluster_info,
                    model_name=model_name,
                )
            else:
                pred = classify_new_ticket(
                    text=novo_texto,
                    model=model,
                    centroids=centroids,
                    cluster_info=cluster_info,
                    model_name=model_name,
                    keyword_bonus=kw_bonus_val,
                )
            best = pred["melhor_grupo"]
            sim_pct = best["percentual_similaridade"]
            conf_cal = best.get("confianca_calibrada", sim_pct)
            margem_pp = pred.get("margem_confianca_pp", 0.0)

            res_col1, res_col2 = st.columns([2, 1])
            conf_label = "Probabilidade estimada" if is_supervised else "Confiança relativa (softmax)"
            with res_col1:
                st.success(
                    f"**Grupo sugerido:** Grupo {best['cluster_id']} — **{best['tema_grupo']}** "
                    f"({conf_label}: **{conf_cal:.1f}%** · Cosseno: {sim_pct:.1f}% · "
                    f"Margem sobre 2º: +{margem_pp:.1f} p.p.)"
                )
                st.progress(min(1.0, max(0.0, conf_cal / 100.0)))
                st.caption(f"Mensagem mais representativa do grupo: *\"{best['frase_representativa']}\"*")
            with res_col2:
                rank_df = pd.DataFrame(pred["ranking"])[
                    ["cluster_id", "tema_grupo", "confianca_calibrada", "percentual_similaridade"]
                ].rename(
                    columns={
                        "cluster_id": "Grupo",
                        "tema_grupo": "Tema",
                        "confianca_calibrada": "Prob. estimada (%)" if is_supervised else "Score rel. (%)",
                        "percentual_similaridade": "Cosseno (%)",
                    }
                )
                st.dataframe(rank_df, use_container_width=True, hide_index=True)
        else:
            st.warning("Digite uma mensagem antes de clicar em identificar.")

    st.divider()

    # ------------------------- DETALHAMENTO DOS GRUPOS -------------------------
    st.subheader("🗂️ Detalhamento dos Grupos")
    for idx, row in dist_df.iterrows():
        cid = int(row["cluster_id"])
        tema = str(row["tema_grupo"])
        qtd = int(row["quantidade"])
        pct = float(row["percentual"])
        info = cluster_info[cid]

        titulo = f"Grupo {cid} — {tema} ({qtd} chamados · {pct:.1f}%)"
        with st.expander(titulo, expanded=(idx == 0)):
            st.markdown(f"**Palavras-chave (TF-IDF):** `{row['palavras_chave'] or 'N/A'}`")
            st.markdown(
                f"<div class='rep-quote'><strong>Mais próximo do centroide:</strong> "
                f"\"{info['frase_representativa']}\"</div>",
                unsafe_allow_html=True,
            )

            grupo_df = df_resultado[df_resultado["cluster_id"] == cid].copy()
            cols_to_show = []
            if id_col and id_col in grupo_df.columns:
                cols_to_show.append(id_col)
            else:
                grupo_df.insert(0, "id_linha", [f"#{i + 1:03d}" for i in grupo_df.index])
                cols_to_show.append("id_linha")

            for extra in ("data", "canal", "similaridade_equipe", "margem_confianca_pp", "confianca_calibrada"):
                if extra in grupo_df.columns and extra != text_col and extra not in cols_to_show:
                    cols_to_show.append(extra)
            cols_to_show.append(text_col)

            st.dataframe(
                grupo_df[cols_to_show],
                use_container_width=True,
                hide_index=True,
            )

    st.divider()

    # ------------------------- EXPORTAÇÃO -------------------------
    st.subheader("⬇️ Exportar Resultado")
    csv_bytes = df_resultado.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="Baixar chamados_agrupados.csv",
        data=csv_bytes,
        file_name="chamados_agrupados.csv",
        mime="text/csv",
        type="primary",
    )

    with st.expander("Pré-visualizar tabela final (com cluster_id e tema_grupo)"):
        st.dataframe(df_resultado, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
