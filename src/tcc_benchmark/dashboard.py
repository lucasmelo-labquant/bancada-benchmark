from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from tcc_benchmark.agent_store import AgentStore
from tcc_benchmark.config import load_models
from tcc_benchmark.paths import BENCHMARK_DIR, ROOT
from tcc_benchmark.secrets import get_secret

st.set_page_config(page_title="Bancada de benchmarks", layout="wide")


def database_path() -> Path:
    return Path(os.getenv("TCC_BENCHMARK_DB", ROOT / "data/runs/benchmark.sqlite3"))


def load_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        return pd.read_sql_query(
            """SELECT r.*, e.content_correct, e.evidence_valid, e.verified_correct,
                      e.numeric_error, e.evaluator, e.notes AS evaluation_notes
               FROM responses r LEFT JOIN evaluations e USING(response_id)
               ORDER BY r.rowid DESC""",
            connection,
        )


def run_command(
    dataset: str,
    model: str,
    modes: list[str],
    repetitions: int,
    top_k: int,
    retrieval_method: str,
) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        "-m",
        "tcc_benchmark",
        "run",
        "--dataset",
        dataset,
        "--model",
        model,
        "--modes",
        ",".join(modes),
        "--repetitions",
        str(repetitions),
        "--top-k",
        str(top_k),
        "--retrieval-method",
        retrieval_method,
        "--db",
        str(database_path()),
        "--allow-draft",
    ]
    return subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False)


st.title("Bancada de benchmarks")
st.caption("Workbench experimental: execução isolada, rastreabilidade e comparação por condição.")

execute_tab, overview_tab, retrieval_tab, answers_tab, qa_tab, agents_tab = st.tabs(
    [
        "Executar",
        "Comparação",
        "Recuperação",
        "Respostas",
        "Qualidade dos dados",
        "Modelos com ferramentas",
    ]
)

with agents_tab:
    root = ROOT / "data/local"
    databases = sorted(root.rglob("*.sqlite3")) if root.is_dir() else []
    if not databases:
        st.info("Importe uma rodada verificada com `tcc_benchmark.fair_workbench`.")
    else:
        database = st.selectbox("Banco de agentes", databases, format_func=lambda p: str(p.relative_to(root)))
        try:
            with AgentStore(database, read_only=True) as store:
                runs = store.list_runs()
                if runs:
                    run_id = st.selectbox("Rodada", [row["run_id"] for row in runs])
                    attempts = store.list_attempts(run_id)
                    if attempts:
                        aid = st.selectbox("Tentativa", [row["attempt_id"] for row in attempts])
                        st.json(next(row for row in attempts if row["attempt_id"] == aid))
                        artifacts = store.list_artifacts(aid)
                        if artifacts:
                            name = st.selectbox("Arquivo", [row["name"] for row in artifacts])
                            st.code(store.read_artifact(aid, name).decode("utf-8", errors="replace"))
        except (sqlite3.Error, OSError, ValueError):
            st.warning("Não foi possível consultar este banco em modo somente leitura.")

with execute_tab:
    st.subheader("Nova execução demonstrativa")
    st.info("A chave é lida da variável de ambiente e nunca é informada nesta interface.")
    left, right = st.columns(2)
    with left:
        dataset = st.selectbox(
            "Conjunto de itens",
            [
                str(path.relative_to(ROOT))
                for path in sorted((BENCHMARK_DIR / "datasets").glob("*.json"))
            ],
        )
        enabled_models = [
            candidate.key for candidate in load_models().values() if candidate.enabled
        ]
        model = st.selectbox("Modelo", enabled_models)
        modes = st.multiselect(
            "Condições",
            ["c0", "c1", "c2", "c3"],
            default=["c0"],
        )
    with right:
        repetitions = st.number_input("Repetições", 1, 10, 1)
        top_k = st.number_input("Trechos recuperados (top-k)", 1, 30, 8)
        retrieval_method = st.selectbox("Recuperador", ["bm25", "dense", "hybrid"])
        selected_provider = load_models()[model].provider if model else None
        variable = {
            "gemini": "GEMINI_API_KEY",
            "openai": "OPENAI_API_KEY",
            "fireworks": "FIREWORKS_API_KEY",
        }.get(selected_provider)
        key_ready = bool(variable and get_secret(variable))
        credential_color = "#15803d" if key_ready else "#b91c1c"
        credential_symbol = "✓" if key_ready else "×"
        credential_label = "disponível" if key_ready else "ausente"
        st.markdown(
            f"""
            <div style="display:flex;align-items:center;gap:0.65rem;margin-top:0.35rem;">
              <span style="display:inline-flex;align-items:center;justify-content:center;
                           width:1.65rem;height:1.65rem;border-radius:50%;
                           background:{credential_color};color:white;font-weight:700;">
                {credential_symbol}
              </span>
              <span><strong>{'Credencial ' + selected_provider if selected_provider else 'Modelo não configurado'}</strong><br>
                    <small>{credential_label if selected_provider else 'Consulte benchmark/configs/models.example.json'}</small></span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    if st.button("Executar benchmark", type="primary", disabled=not key_ready or not modes):
        with st.spinner("Executando chamadas independentes..."):
            completed = run_command(
                dataset,
                model,
                modes,
                int(repetitions),
                int(top_k),
                retrieval_method,
            )
        output = "\n".join(part for part in [completed.stdout, completed.stderr] if part.strip())
        if completed.returncode == 0:
            st.success("Rodada concluída sem erros de API.")
        else:
            st.error("Rodada interrompida. Consulte o diagnóstico abaixo antes de retomar.")
        st.code(output or f"exit_code={completed.returncode}", language="text")

frame = load_frame(database_path())

with overview_tab:
    if frame.empty:
        st.warning("Ainda não há respostas persistidas.")
    else:
        success = frame[frame["status"] == "success"].copy()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Respostas", len(frame))
        c2.metric("Sucesso de API", f"{100 * len(success) / len(frame):.1f}%")
        c3.metric("Tokens", f"{int(frame['total_tokens'].sum()):,}".replace(",", "."))
        c4.metric("Custo observado", f"US$ {frame['cost_usd'].fillna(0).sum():.4f}")

        scored = success.dropna(subset=["verified_correct"])
        if not scored.empty:
            summary = scored.groupby(["model_key", "mode"], as_index=False).agg(
                acuracia_verificada=("verified_correct", "mean"),
                custo_usd=("cost_usd", "sum"),
                latencia_mediana=("latency_seconds", "median"),
                n=("response_id", "count"),
            )
            condition_labels = {
                "c0_closed_book": "C0",
                "c1_oracle_context": "C1",
                "c2_corpus_retrieval": "C2",
                "c3_web_search": "C3",
            }
            summary["Condição"] = summary["mode"].map(condition_labels).fillna(summary["mode"])
            summary["Modelo"] = summary["model_key"]
            st.warning(
                f"Prévia operacional: {len(scored)} resposta(s) corrigida(s). "
                "Este painel ainda não permite comparar modelos ou condições."
            )
            figure = px.bar(
                summary,
                x="Condição",
                y="acuracia_verificada",
                color="Modelo",
                barmode="group",
                text_auto=".1%",
                labels={"acuracia_verificada": "Acurácia verificável"},
            )
            figure.update_yaxes(range=[0, 1])
            st.plotly_chart(figure, width="stretch")
            st.dataframe(summary, width="stretch", hide_index=True)
        else:
            st.info(
                "Itens baseados em critérios aguardam adjudicação; resultados determinísticos aparecem automaticamente."
            )

with retrieval_tab:
    retrieval_rows = (
        frame[frame["mode"].isin(["c1_oracle_context", "c2_corpus_retrieval"])]
        if not frame.empty
        else frame
    )
    if retrieval_rows.empty:
        st.warning("Ainda não há execuções documentais.")
    else:
        condition_labels = {
            "c1_oracle_context": "C1 - evidência fornecida",
            "c2_corpus_retrieval": "C2 - recuperação no acervo",
        }
        response_labels = {
            row["response_id"]: (
                f"{row['item_id']} | {condition_labels.get(row['mode'], row['mode'])}"
            )
            for _, row in retrieval_rows.iterrows()
        }
        selected = st.selectbox(
            "Resposta",
            retrieval_rows["response_id"].tolist(),
            key="retrieval_response",
            format_func=response_labels.get,
        )
        row = retrieval_rows.loc[retrieval_rows["response_id"] == selected].iloc[0]
        chunks = json.loads(row["retrieved_json"])
        st.write(
            f"**Item:** `{row['item_id']}` | "
            f"**Condição:** {condition_labels.get(row['mode'], row['mode'])}"
        )
        for chunk in chunks:
            with st.expander(
                f"#{chunk['rank']} {chunk['document_title']} | p. {chunk.get('page_start')} | score {chunk['score']:.4f}"
            ):
                st.write(chunk["text"])

with answers_tab:
    if frame.empty:
        st.warning("Ainda não há respostas.")
    else:
        filters = st.columns(4)
        selected_model = filters[0].selectbox(
            "Modelo", ["Todos", *sorted(frame["model_key"].unique())]
        )
        selected_mode = filters[1].selectbox("Condição", ["Todos", *sorted(frame["mode"].unique())])
        selected_item = filters[2].selectbox("Item", ["Todos", *sorted(frame["item_id"].unique())])
        status_options = ["Todos", *sorted(frame["status"].unique())]
        status_labels = {"Todos": "Todos", "success": "Concluída", "error": "Falha"}
        selected_status = filters[3].selectbox(
            "Estado",
            status_options,
            index=status_options.index("success") if "success" in status_options else 0,
            format_func=lambda value: status_labels.get(value, value),
        )
        filtered = frame.copy()
        for column, value in [
            ("model_key", selected_model),
            ("mode", selected_mode),
            ("item_id", selected_item),
            ("status", selected_status),
        ]:
            if value != "Todos":
                filtered = filtered[filtered[column] == value]
        if filtered.empty:
            st.warning("Nenhuma resposta corresponde aos filtros selecionados.")
            st.stop()
        display = filtered.copy()
        display["mode"] = (
            display["mode"]
            .map(
                {
                    "c0_closed_book": "C0",
                    "c1_oracle_context": "C1",
                    "c2_corpus_retrieval": "C2",
                    "c3_web_search": "C3",
                }
            )
            .fillna(display["mode"])
        )
        display["status"] = (
            display["status"]
            .map({"success": "Concluída", "error": "Falha"})
            .fillna(display["status"])
        )
        display["verified_correct"] = (
            display["verified_correct"].map({1.0: "Sim", 0.0: "Não"}).fillna("Pendente")
        )
        st.dataframe(
            display[
                [
                    "item_id",
                    "mode",
                    "status",
                    "verified_correct",
                    "latency_seconds",
                    "total_tokens",
                    "cost_usd",
                ]
            ].rename(
                columns={
                    "item_id": "Item",
                    "mode": "Condição",
                    "status": "Estado",
                    "verified_correct": "Correção",
                    "latency_seconds": "Latência (s)",
                    "total_tokens": "Tokens",
                    "cost_usd": "Custo (US$)",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        response_labels = {
            row["response_id"]: (f"{row['item_id']} | {row['mode']} | {str(row['run_id'])[:28]}")
            for _, row in filtered.iterrows()
        }
        selected_response = st.selectbox(
            "Inspecionar resposta",
            filtered["response_id"].tolist(),
            format_func=response_labels.get,
        )
        row = filtered.loc[filtered["response_id"] == selected_response].iloc[0]
        if pd.notna(row["payload_json"]) and row["payload_json"]:
            st.json(json.loads(row["payload_json"]))
        if pd.notna(row["error"]) and row["error"]:
            st.error(row["error"])

with qa_tab:
    manifest = ROOT / "data/corpus/manifest.json"
    if manifest.exists():
        report = json.loads(manifest.read_text(encoding="utf-8"))
        a, b, c = st.columns(3)
        a.metric("Documentos", report["document_count"])
        b.metric("Unidades de página", report["page_units"])
        c.metric("Sinais de OCR", report["ocr_flags"])
        documents = pd.DataFrame(report["documents"])
        documents["collection"] = documents["collection"].str.upper()
        documents["provenance_status"] = (
            documents["provenance_status"]
            .map({"complete": "Completa", "incomplete": "Incompleta"})
            .fillna(documents["provenance_status"])
        )
        st.dataframe(
            documents[
                ["collection", "title", "page_units", "ocr_flags", "provenance_status", "sha256"]
            ].rename(
                columns={
                    "collection": "Coleção",
                    "title": "Documento",
                    "page_units": "Unidades de página",
                    "ocr_flags": "Sinais de OCR",
                    "provenance_status": "Proveniência",
                    "sha256": "SHA-256",
                }
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.warning("Gere o manifesto com `tcc-benchmark corpus-audit`.")
