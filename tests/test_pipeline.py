"""Testes unitários leves para o pipeline NLP sem baixar modelos remotos."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import clustering as cl
from app import read_csv_bytes


class FakeEmbeddingModel:
    """Mock determinístico de SentenceTransformer baseado em vetores unitários."""

    def __init__(self, mapping: dict[str, np.ndarray], dim: int = 4, model_name: str = cl.DEFAULT_MODEL_NAME):
        self.mapping = mapping
        self.dim = dim
        self._ticket_model_name = model_name
        self.recorded_inputs: list[list[str]] = []

    def encode(
        self,
        sentences: Sequence[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        self.recorded_inputs.append(list(sentences))
        rows = []
        for text in sentences:
            low = text.lower()
            vec = np.full(self.dim, 0.1, dtype=np.float32)
            for key, target in self.mapping.items():
                if key in low:
                    vec = np.asarray(target, dtype=np.float32).copy()
                    break
            if normalize_embeddings:
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
            rows.append(vec)
        return np.vstack(rows).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Pré-processamento de texto e validação de CSV / DataFrame
# ---------------------------------------------------------------------------


def test_clean_text_and_tokenization():
    assert cl._clean_text("  Falha   no   disjuntor \n principal  ") == "Falha no disjuntor principal"
    assert cl._clean_text(None) == ""
    assert cl._clean_text(float("nan")) == ""
    assert cl._clean_text(123) == "123"

    assert cl._strip_accents("Automação Elétrica") == "Automacao Eletrica"

    tokens = cl._tokenize_pt("O pagamento via Pix no app falhou com erro de conexão!")
    assert "pix" in tokens
    assert "app" in tokens
    assert "pagamento" in tokens
    assert "conexao" in tokens
    assert "o" not in tokens
    assert "via" not in tokens


def test_generate_embeddings_applies_e5_prefixes():
    model = FakeEmbeddingModel({"motor": np.array([1.0, 0.0, 0.0, 0.0])})

    emb_passage = cl.generate_embeddings(["Motor elétrico"], model=model, is_query=False)
    emb_query = cl.generate_embeddings(["Motor elétrico"], model=model, is_query=True)

    assert emb_passage.shape == (1, 4)
    assert emb_query.shape == (1, 4)
    assert model.recorded_inputs[0] == ["passage: Motor elétrico"]
    assert model.recorded_inputs[1] == ["query: Motor elétrico"]


def test_read_csv_bytes_handles_separators_and_encodings():
    csv_utf8 = "id,mensagem\n1,Queda de tensão\n2,Vazamento de óleo\n".encode("utf-8-sig")
    df_utf8 = read_csv_bytes(csv_utf8)
    assert list(df_utf8.columns) == ["id", "mensagem"]
    assert len(df_utf8) == 2

    csv_latin1 = "id;descricao\n1;Falha elétrica\n2;Manutenção mecânica\n".encode("latin-1")
    df_latin1 = read_csv_bytes(csv_latin1)
    assert list(df_latin1.columns) == ["id", "descricao"]
    assert df_latin1.loc[0, "descricao"] == "Falha elétrica"


def test_pipeline_csv_column_and_input_validation():
    df_bad = pd.DataFrame({"outra_coluna": ["texto 1", "texto 2"]})
    model = FakeEmbeddingModel({})

    with pytest.raises(KeyError):
        cl.run_clustering_pipeline(df_bad, text_column="mensagem", model=model)

    with pytest.raises(KeyError):
        cl.run_zero_shot_pipeline(df_bad, text_column="mensagem", model=model)

    train_single_class = pd.DataFrame({"descricao": ["a", "b"], "equipe": ["Elétrica", "Elétrica"]})
    df_target = pd.DataFrame({"descricao": ["c"]})
    with pytest.raises(ValueError, match="pelo menos 2 equipes"):
        cl.run_supervised_pipeline(
            df=df_target,
            text_column="descricao",
            train_df=train_single_class,
            train_text_column="descricao",
            train_label_column="equipe",
            model=model,
        )

    with pytest.raises(ValueError, match="não pode estar vazio"):
        cl.classify_new_ticket("   ", model=model, centroids={0: np.ones(4)}, cluster_info={})


# ---------------------------------------------------------------------------
# 2. Confiança calibrada (softmax) e margem de confiança (1ª vs 2ª equipe)
# ---------------------------------------------------------------------------


def test_calibrated_confidence_softmax_properties():
    scores = np.array([0.86, 0.82, 0.80], dtype=np.float32)
    probs = cl._calibrated_confidence(scores, temperature=0.025)

    assert np.isclose(np.sum(probs), 1.0, atol=1e-6)
    assert probs[0] > probs[1] > probs[2]

    # Temperatura menor aumenta a concentração na classe vencedora
    probs_sharp = cl._calibrated_confidence(scores, temperature=0.01)
    assert probs_sharp[0] > probs[0]

    # Empate exato produz distribuição uniforme
    tied = cl._calibrated_confidence(np.array([0.85, 0.85], dtype=np.float32), temperature=0.025)
    assert np.allclose(tied, [0.5, 0.5], atol=1e-6)


def test_zero_shot_calibrated_confidence_and_margin_pp():
    teams = {
        "Elétrica": ["disjuntor desarmando"],
        "Mecânica": ["rolamento travado"],
        "Hidráulica": ["vazamento de óleo"],
    }
    mapping = {
        "disjuntor": np.array([1.0, 0.0, 0.0, 0.0]),
        "rolamento": np.array([0.0, 1.0, 0.0, 0.0]),
        "oleo": np.array([0.0, 0.0, 1.0, 0.0]),
        "óleo": np.array([0.0, 0.0, 1.0, 0.0]),
        # Chamado mais próximo de Elétrica (cos = 0.8) do que de Mecânica (cos = 0.6)
        "painel": np.array([0.8, 0.6, 0.0, 0.0]),
    }
    model = FakeEmbeddingModel(mapping, dim=4)
    df = pd.DataFrame({"descricao": ["Curto no painel", "Barulho no rolamento"]})

    result = cl.run_zero_shot_pipeline(
        df=df,
        text_column="descricao",
        model=model,
        team_descriptions=teams,
        temperature=0.1,
    )
    df_res = result["df_resultado"]

    assert df_res.loc[0, "tema_grupo"] == "Elétrica"
    assert df_res.loc[1, "tema_grupo"] == "Mecânica"

    # Para "Curto no painel": scores = [0.8, 0.6, 0.0] -> margem = (0.8 - 0.6) * 100 = 20.0 p.p.
    expected_probs = cl._calibrated_confidence(np.array([0.8, 0.6, 0.0], dtype=np.float32), temperature=0.1)
    assert df_res.loc[0, "margem_confianca_pp"] == pytest.approx(20.0, abs=0.1)
    assert df_res.loc[0, "confianca_calibrada"] == pytest.approx(round(float(expected_probs[0] * 100.0), 1), abs=0.1)

    # Classificação individual deve produzir a mesma margem e equipe vencedora
    pred = cl.classify_new_ticket(
        text="Curto no painel",
        model=model,
        centroids=result["centroids"],
        cluster_info=result["cluster_info"],
        temperature=0.1,
    )
    assert pred["melhor_grupo"]["tema_grupo"] == "Elétrica"
    assert pred["margem_confianca_pp"] == pytest.approx(20.0, abs=0.1)
    assert pred["melhor_grupo"]["confianca_calibrada"] == pytest.approx(
        round(float(expected_probs[0] * 100.0), 1), abs=0.1
    )


# ---------------------------------------------------------------------------
# 3. Treinamento e predição supervisionada (LogisticRegression)
# ---------------------------------------------------------------------------


def test_supervised_logistic_regression_on_synthetic_embeddings():
    rng = np.random.default_rng(42)
    centers = {
        "Elétrica": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "Mecânica": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        "Automação/CLP": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
    }

    train_rows = []
    train_vecs = []
    for team, center in centers.items():
        for idx in range(8):
            train_rows.append({"descricao": f"chamado {team} {idx}", "equipe": team})
            train_vecs.append(center + rng.normal(0.0, 0.05, size=4).astype(np.float32))

    train_df = pd.DataFrame(train_rows)
    X_train = np.vstack(train_vecs)

    target_df = pd.DataFrame(
        {"descricao": ["novo eletrica", "novo mecanica", "novo automacao"]}
    )
    X_target = np.vstack(
        [
            centers["Elétrica"] + np.array([0.0, 0.03, 0.0, 0.0], dtype=np.float32),
            centers["Mecânica"] + np.array([0.03, 0.0, 0.0, 0.0], dtype=np.float32),
            centers["Automação/CLP"] + np.array([0.0, 0.0, 0.0, 0.03], dtype=np.float32),
        ]
    )

    model = FakeEmbeddingModel(
        {
            "disjuntor": centers["Elétrica"],
            "engrenagem": centers["Mecânica"],
            "sensor": centers["Automação/CLP"],
        },
        dim=4,
    )

    result = cl.run_supervised_pipeline(
        df=target_df,
        text_column="descricao",
        train_df=train_df,
        train_text_column="descricao",
        train_label_column="equipe",
        model=model,
        embeddings=X_target,
        train_embeddings=X_train,
    )

    assert isinstance(result["classifier"], LogisticRegression)
    df_res = result["df_resultado"]
    assert df_res["tema_grupo"].tolist() == ["Elétrica", "Mecânica", "Automação/CLP"]
    assert (df_res["confianca_calibrada"] > 60.0).all()
    assert (df_res["margem_confianca_pp"] > 30.0).all()
    assert result["metrics"]["treino_total"] == 24
    assert result["metrics"]["treino_classes"] == 3

    # Predição unitária em tempo real usando o classificador treinado
    pred = cl.classify_new_ticket_supervised(
        text="Falha no sensor indutivo",
        model=model,
        classifier=result["classifier"],
        cluster_info=result["cluster_info"],
    )
    assert pred["melhor_grupo"]["tema_grupo"] == "Automação/CLP"
    assert pred["margem_confianca_pp"] > 30.0
    assert len(pred["ranking"]) == 3


# ---------------------------------------------------------------------------
# 4. Clustering, c-TF-IDF e robustez de dados
# ---------------------------------------------------------------------------


def test_cluster_embeddings_agglomerative_kmeans_and_edge_cases():
    embs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.98, 0.02, 0.0],
            [0.0, 1.0, 0.0],
            [0.02, 0.98, 0.0],
        ],
        dtype=np.float32,
    )
    assert cl.cluster_embeddings(np.empty((0, 3), dtype=np.float32)).tolist() == []
    assert cl.cluster_embeddings(embs[:1]).tolist() == [0]

    labels_agg = cl.cluster_embeddings(embs, method="agglomerative", n_clusters=2)
    labels_km = cl.cluster_embeddings(embs, method="kmeans", n_clusters=2, random_state=42)
    assert len(set(labels_agg.tolist())) == 2
    assert len(set(labels_km.tolist())) == 2
    assert labels_agg[0] == labels_agg[1]
    assert labels_agg[2] == labels_agg[3]

    # n_clusters maior que n_samples é limitado ao número de amostras
    labels_clamped = cl.cluster_embeddings(embs[:2], method="kmeans", n_clusters=10)
    assert len(set(labels_clamped.tolist())) == 2

    with pytest.raises(ValueError, match="desconhecido"):
        cl.cluster_embeddings(embs, method="invalido")


def test_clustering_pipeline_and_ctfidf_keywords():
    df = pd.DataFrame(
        {
            "mensagem": [
                "Disjuntor desarmando no painel elétrico",
                "Curto-circuito no painel elétrico principal",
                "Vazamento de óleo hidráulico no cilindro",
                "Pressão baixa no cilindro hidráulico",
            ]
        }
    )
    embs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.95, 0.05, 0.0],
            [0.0, 1.0, 0.0],
            [0.05, 0.95, 0.0],
        ],
        dtype=np.float32,
    )
    model = FakeEmbeddingModel({}, dim=3)
    res = cl.run_clustering_pipeline(
        df=df,
        text_column="mensagem",
        model=model,
        embeddings=embs,
        method="agglomerative",
        n_clusters=2,
        top_k_terms=2,
    )
    assert res["metrics"]["num_grupos"] == 2
    assert res["metrics"]["total_chamados"] == 4
    assert all(len(info["palavras_chave"]) >= 1 for info in res["cluster_info"].values())


def test_read_csv_bytes_empty_raises_value_error():
    with pytest.raises(ValueError, match="Não foi possível ler o arquivo CSV"):
        read_csv_bytes(b"")


def test_assign_positional_industrial_labels_validation():
    from app import _assign_positional_industrial_labels, load_preloaded_industrial_train

    df_ok = pd.DataFrame({"id": [f"M-{i}" for i in range(50)], "descricao": [f"desc {i}" for i in range(50)]})
    labeled = _assign_positional_industrial_labels(df_ok, "fake.csv")
    assert len(labeled) == 50
    assert labeled["equipe"].value_counts().to_dict() == {
        "Elétrica": 10,
        "Mecânica": 10,
        "Automação/CLP": 10,
        "Hidráulica/Pneumática": 10,
        "Predial/Utilidades": 10,
    }

    with pytest.raises(ValueError, match="Estrutura inesperada"):
        _assign_positional_industrial_labels(pd.DataFrame({"texto": ["a"] * 50}), "bad_cols.csv")

    with pytest.raises(ValueError, match="Quantidade inesperada"):
        _assign_positional_industrial_labels(df_ok.iloc[:49].copy(), "bad_len.csv")

    # Datasets oficiais versionados devem passar na validação de hash e retornar 100 registros
    preloaded = load_preloaded_industrial_train()
    assert preloaded is not None
    assert len(preloaded) == 100


def test_normalize_rows_and_keyword_bonus_and_tie_margin():
    mat = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normed = cl._normalize_rows(mat)
    assert np.allclose(normed[0], [0.6, 0.8], atol=1e-6)
    assert np.allclose(normed[1], [0.0, 0.0], atol=1e-6)

    teams = {
        "Elétrica": ["disjuntor desarmando"],
        "Mecânica": ["rolamento travado"],
    }
    bonus = cl._compute_keyword_bonus_matrix(
        ["O disjuntor desarmando parou a linha"],
        teams,
        bonus_per_match=0.03,
        max_bonus=0.06,
    )
    assert bonus[0, 0] == pytest.approx(0.03, abs=1e-6)
    assert bonus[0, 1] == pytest.approx(0.0, abs=1e-6)

    # Empate exato entre dois protótipos -> margem 0.0 p.p. e score relativo 50.0%
    model = FakeEmbeddingModel({"empate": np.array([1.0, 1.0, 0.0])}, dim=3)
    centroids = {
        0: np.array([1.0, 0.0, 0.0], dtype=np.float32),
        1: np.array([0.0, 1.0, 0.0], dtype=np.float32),
    }
    info = {
        0: {"tema_grupo": "A", "frase_representativa": "a", "quantidade": 1},
        1: {"tema_grupo": "B", "frase_representativa": "b", "quantidade": 1},
    }
    pred = cl.classify_new_ticket("empate", model=model, centroids=centroids, cluster_info=info)
    assert pred["margem_confianca_pp"] == pytest.approx(0.0, abs=0.1)
    assert pred["melhor_grupo"]["confianca_calibrada"] == pytest.approx(50.0, abs=0.1)
