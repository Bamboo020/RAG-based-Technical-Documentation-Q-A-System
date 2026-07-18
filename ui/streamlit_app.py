"""Streamlit demonstration interface for the FastAPI RAG service."""

from __future__ import annotations

import os
from typing import Any

import streamlit as st

from ui.api_client import APIError, RAGAPIClient


DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
CHUNK_SIZES = (256, 512, 1024)
DOCUMENT_STATUS_LABELS = {
    "pending": "等待处理",
    "processing": "处理中",
    "ready": "就绪",
    "failed": "失败",
}


@st.cache_resource
def get_api_client(base_url: str) -> RAGAPIClient:
    """Reuse an HTTP connection pool across Streamlit reruns."""

    return RAGAPIClient(base_url)


def main(api: RAGAPIClient | None = None) -> None:
    """Render the complete T13 demo workflow."""

    st.set_page_config(page_title="RAG 技术文档问答系统", page_icon="📚", layout="wide")
    _initialize_state()
    api = api or get_api_client(
        os.getenv("API_BASE_URL", DEFAULT_API_BASE_URL)
    )

    st.title("RAG 技术文档问答系统")
    st.caption("通过 FastAPI 导入技术文档，并基于可定位的来源引用进行问答。")
    _show_notice()

    user = _render_user_selector(api)
    if user is None:
        st.info("请先在左侧创建或选择一个演示用户。")
        return

    selected_knowledge_base = _render_knowledge_base_selector(api, user)
    if selected_knowledge_base is None:
        st.info("请先在左侧创建并选择一个知识库。")
        return

    st.subheader(selected_knowledge_base["name"])
    if selected_knowledge_base.get("description"):
        st.caption(selected_knowledge_base["description"])

    document_tab, qa_tab, experiment_tab = st.tabs(
        ["文档管理", "知识库问答", "实验矩阵"]
    )
    with document_tab:
        documents = _render_document_management(
            api,
            user_id=user["id"],
            knowledge_base_id=selected_knowledge_base["id"],
        )
    with qa_tab:
        _render_qa(
            api,
            user_id=user["id"],
            knowledge_base_id=selected_knowledge_base["id"],
            documents=documents,
        )
    with experiment_tab:
        _render_experiments(api, user_id=user["id"])


def _initialize_state() -> None:
    st.session_state.setdefault("demo_users", {})
    st.session_state.setdefault("active_user_id", None)
    st.session_state.setdefault("active_knowledge_base_id", None)
    st.session_state.setdefault("last_qa", None)
    st.session_state.setdefault("last_experiment", None)


def _show_notice() -> None:
    notice = st.session_state.pop("notice", None)
    if not notice:
        return
    level, message = notice
    getattr(st, level)(message)


def _set_notice(level: str, message: str) -> None:
    st.session_state["notice"] = (level, message)


def _render_user_selector(api: RAGAPIClient) -> dict[str, Any] | None:
    st.sidebar.header("用户与知识库")
    with st.sidebar.form("user_form", clear_on_submit=True):
        username = st.text_input(
            "演示用户名",
            placeholder="例如：alice",
            key="new_username",
        )
        select_user = st.form_submit_button(
            "创建或选择用户",
            use_container_width=True,
        )

    if select_user:
        if not username.strip():
            st.sidebar.error("请输入演示用户名。")
        else:
            try:
                user = api.create_user(username.strip())
            except APIError as exc:
                st.sidebar.error(str(exc))
            else:
                st.session_state.demo_users[user["id"]] = user
                st.session_state.known_user_selector = user["id"]
                _activate_user(user["id"])
                _set_notice("success", f"已选择用户：{user['username']}")
                st.rerun()

    users = list(st.session_state.demo_users.values())
    if not users:
        return None

    user_ids = [user["id"] for user in users]
    active_user_id = st.session_state.active_user_id
    if active_user_id not in user_ids:
        active_user_id = user_ids[0]
        st.session_state.active_user_id = active_user_id

    selected_user_id = st.sidebar.selectbox(
        "当前用户",
        options=user_ids,
        index=user_ids.index(active_user_id),
        format_func=lambda user_id: st.session_state.demo_users[user_id]["username"],
        key="known_user_selector",
    )
    if selected_user_id != st.session_state.active_user_id:
        _activate_user(selected_user_id)
        st.rerun()
    st.sidebar.caption("同名用户会由 FastAPI 返回已有记录。")
    return st.session_state.demo_users[selected_user_id]


def _activate_user(user_id: str) -> None:
    st.session_state.active_user_id = user_id
    st.session_state.active_knowledge_base_id = None
    st.session_state.last_qa = None
    st.session_state.pop("knowledge_base_selector", None)


def _render_knowledge_base_selector(
    api: RAGAPIClient,
    user: dict[str, Any],
) -> dict[str, Any] | None:
    with st.sidebar.expander("创建知识库"):
        with st.form("knowledge_base_form", clear_on_submit=True):
            name = st.text_input("名称", key="new_knowledge_base_name")
            description = st.text_area(
                "描述（可选）",
                key="new_knowledge_base_description",
            )
            create = st.form_submit_button("创建", use_container_width=True)
        if create:
            if not name.strip():
                st.error("请输入知识库名称。")
            else:
                try:
                    knowledge_base = api.create_knowledge_base(
                        user["id"],
                        name=name.strip(),
                        description=description.strip() or None,
                    )
                except APIError as exc:
                    st.error(str(exc))
                else:
                    st.session_state.active_knowledge_base_id = knowledge_base["id"]
                    st.session_state.last_qa = None
                    st.session_state.pop("knowledge_base_selector", None)
                    _set_notice(
                        "success",
                        f"知识库“{knowledge_base['name']}”已创建。",
                    )
                    st.rerun()

    try:
        knowledge_bases = api.list_knowledge_bases(user["id"])
    except APIError as exc:
        st.sidebar.error(str(exc))
        return None
    if not knowledge_bases:
        return None

    by_id = {knowledge_base["id"]: knowledge_base for knowledge_base in knowledge_bases}
    knowledge_base_ids = list(by_id)
    active_id = st.session_state.active_knowledge_base_id
    if active_id not in by_id:
        active_id = knowledge_base_ids[0]
        st.session_state.active_knowledge_base_id = active_id

    selected_id = st.sidebar.selectbox(
        "当前知识库",
        options=knowledge_base_ids,
        index=knowledge_base_ids.index(active_id),
        format_func=lambda knowledge_base_id: by_id[knowledge_base_id]["name"],
        key="knowledge_base_selector",
    )
    if selected_id != st.session_state.active_knowledge_base_id:
        st.session_state.active_knowledge_base_id = selected_id
        st.session_state.last_qa = None
    return by_id[selected_id]


def _render_document_management(
    api: RAGAPIClient,
    *,
    user_id: str,
    knowledge_base_id: str,
) -> list[dict[str, Any]]:
    st.markdown("#### 导入文档")
    upload_column, github_column = st.columns(2)

    with upload_column:
        with st.form("upload_document_form", clear_on_submit=True):
            uploaded_file = st.file_uploader(
                "上传 PDF / Markdown",
                type=["pdf", "md", "markdown"],
            )
            upload_chunk_size = st.selectbox(
                "Chunk size",
                CHUNK_SIZES,
                index=1,
                key="upload_chunk_size",
            )
            upload = st.form_submit_button("上传并处理", use_container_width=True)
        if upload:
            if uploaded_file is None:
                st.error("请选择 PDF 或 Markdown 文件。")
            else:
                try:
                    document = api.upload_document(
                        user_id,
                        knowledge_base_id=knowledge_base_id,
                        chunk_size=upload_chunk_size,
                        filename=uploaded_file.name,
                        content=uploaded_file.getvalue(),
                        content_type=uploaded_file.type or "application/octet-stream",
                    )
                except APIError as exc:
                    st.error(str(exc))
                else:
                    _set_notice("success", f"已接收文档：{document['filename']}")
                    st.rerun()

    with github_column:
        with st.form("github_document_form", clear_on_submit=True):
            repository_url = st.text_input(
                "GitHub 仓库 URL",
                placeholder="https://github.com/owner/repository",
            )
            github_chunk_size = st.selectbox(
                "Chunk size",
                CHUNK_SIZES,
                index=1,
                key="github_chunk_size",
            )
            import_github = st.form_submit_button(
                "导入 README",
                use_container_width=True,
            )
        if import_github:
            if not repository_url.strip():
                st.error("请输入 GitHub 仓库 URL。")
            else:
                try:
                    document = api.import_github(
                        user_id,
                        knowledge_base_id=knowledge_base_id,
                        repository_url=repository_url.strip(),
                        chunk_size=github_chunk_size,
                    )
                except APIError as exc:
                    st.error(str(exc))
                else:
                    _set_notice("success", f"已接收 GitHub 文档：{document['filename']}")
                    st.rerun()

    st.markdown("#### 文档状态")
    if st.button("刷新状态", key="refresh_documents"):
        st.rerun()
    try:
        documents = api.list_documents(user_id, knowledge_base_id)
    except APIError as exc:
        st.error(str(exc))
        return []

    if not documents:
        st.info("当前知识库还没有文档。")
        return []

    rows = [
        {
            "文档": document["filename"],
            "来源": document["source_type"],
            "状态": DOCUMENT_STATUS_LABELS.get(
                document["status"], document["status"]
            ),
            "Chunk size": document["chunk_size"],
            "Chunk 数量": document.get("chunk_count", 0),
            "错误": document.get("error_message") or "",
        }
        for document in documents
    ]
    st.dataframe(rows, hide_index=True, use_container_width=True)

    document_by_id = {document["id"]: document for document in documents}
    delete_column, button_column = st.columns([4, 1])
    with delete_column:
        delete_id = st.selectbox(
            "选择要删除的文档",
            options=list(document_by_id),
            format_func=lambda document_id: document_by_id[document_id]["filename"],
            key="delete_document_selector",
        )
    with button_column:
        st.write("")
        st.write("")
        delete = st.button(
            "删除文档",
            type="secondary",
            use_container_width=True,
        )
    if delete:
        try:
            api.delete_document(user_id, delete_id)
        except APIError as exc:
            st.error(str(exc))
        else:
            _set_notice(
                "success",
                f"文档“{document_by_id[delete_id]['filename']}”已删除。",
            )
            st.rerun()
    return documents


def _render_qa(
    api: RAGAPIClient,
    *,
    user_id: str,
    knowledge_base_id: str,
    documents: list[dict[str, Any]],
) -> None:
    ready_documents = [document for document in documents if document["status"] == "ready"]
    if not ready_documents:
        st.info("至少需要一篇状态为“就绪”的文档后才能提问。")

    with st.form("qa_form"):
        question = st.text_area(
            "问题",
            placeholder="例如：如何执行数据库迁移？",
            height=120,
        )
        candidate_column, final_column, rerank_column = st.columns(3)
        with candidate_column:
            candidate_k = st.number_input(
                "candidate_k",
                min_value=1,
                max_value=100,
                value=20,
                step=1,
            )
        with final_column:
            final_k = st.number_input(
                "final_k",
                min_value=1,
                max_value=100,
                value=5,
                step=1,
            )
        with rerank_column:
            use_rerank = st.toggle("启用 rerank", value=False)
        submit = st.form_submit_button(
            "提问",
            type="primary",
            use_container_width=True,
            disabled=not ready_documents,
        )

    if submit:
        if not question.strip():
            st.error("请输入问题。")
        elif final_k > candidate_k:
            st.error("final_k 不能大于 candidate_k。")
        else:
            try:
                with st.spinner("正在检索并生成答案……"):
                    st.session_state.last_qa = api.ask(
                        user_id,
                        knowledge_base_id=knowledge_base_id,
                        question=question.strip(),
                        candidate_k=int(candidate_k),
                        final_k=int(final_k),
                        use_rerank=use_rerank,
                    )
            except APIError as exc:
                st.error(str(exc))

    result = st.session_state.last_qa
    if result:
        _render_qa_result(result)


def _render_qa_result(result: dict[str, Any]) -> None:
    st.markdown("#### 答案")
    if result.get("insufficient_context"):
        st.warning("当前知识库证据不足，以下内容未被视为可靠回答。")
    st.write(result.get("answer") or "（无答案）")

    st.markdown("#### 引用")
    citations = result.get("citations") or []
    retrieval_by_chunk = {
        item["chunk_id"]: item for item in result.get("retrieval_results") or []
    }
    if not citations:
        st.info("本次回答没有可验证引用。")
    for index, citation in enumerate(citations, start=1):
        document_name = citation.get("document_name") or "未知文档"
        location = _citation_location(citation)
        with st.expander(f"[{index}] {document_name} · {location}", expanded=True):
            st.markdown(f"**标题：** {citation.get('heading') or '未提供'}")
            st.markdown(f"**页码：** {citation.get('page_number') or '不适用'}")
            st.markdown("**引用原文：**")
            st.text(citation.get("quote") or "")
            retrieved = retrieval_by_chunk.get(citation.get("chunk_id"))
            if retrieved and retrieved.get("content"):
                st.markdown("**完整检索片段：**")
                st.text(retrieved["content"])

    _render_metrics(result.get("metrics") or {})


def _citation_location(citation: dict[str, Any]) -> str:
    if citation.get("page_number") is not None:
        return f"第 {citation['page_number']} 页"
    if citation.get("heading"):
        return str(citation["heading"])
    return "位置未提供"


def _render_metrics(metrics: dict[str, Any]) -> None:
    st.markdown("#### 调用统计")
    latency_fields = [
        ("总延迟", "total_ms"),
        ("Embedding", "embedding_ms"),
        ("检索", "retrieval_ms"),
        ("Rerank", "rerank_ms"),
        ("生成", "generation_ms"),
    ]
    for column, (label, key) in zip(st.columns(5), latency_fields, strict=True):
        value = metrics.get(key)
        column.metric(label, f"{value:.1f} ms" if value is not None else "未知")

    input_tokens = metrics.get("input_tokens")
    output_tokens = metrics.get("output_tokens")
    total_tokens = (
        input_tokens + output_tokens
        if input_tokens is not None and output_tokens is not None
        else None
    )
    estimated_cost = metrics.get("estimated_cost")
    token_columns = st.columns(4)
    token_columns[0].metric("输入 Tokens", input_tokens if input_tokens is not None else "未知")
    token_columns[1].metric("输出 Tokens", output_tokens if output_tokens is not None else "未知")
    token_columns[2].metric("总 Tokens", total_tokens if total_tokens is not None else "未知")
    token_columns[3].metric(
        "估算 Cost",
        f"{estimated_cost:.8f}" if estimated_cost is not None else "未知",
    )


def _render_experiments(api: RAGAPIClient, *, user_id: str) -> None:
    st.markdown("#### 实验配置")
    st.caption(
        "每组实验只检索对应 chunk size 的真实索引；完整矩阵需要 256、512、1024 三套索引。"
    )
    with st.form("experiment_form"):
        chunk_column, top_k_column, rerank_column = st.columns(3)
        with chunk_column:
            chunk_size = st.selectbox(
                "Chunk size", CHUNK_SIZES, index=1, key="experiment_chunk_size"
            )
        with top_k_column:
            top_k = st.selectbox(
                "Top-k", (3, 5, 10), index=1, key="experiment_top_k"
            )
        with rerank_column:
            use_rerank = st.toggle(
                "启用 rerank", value=False, key="experiment_use_rerank"
            )
        selected_run, full_run = st.columns(2)
        with selected_run:
            run_selected = st.form_submit_button(
                "运行所选配置", type="primary", use_container_width=True
            )
        with full_run:
            run_all = st.form_submit_button(
                "运行完整 18 组", use_container_width=True
            )

    if run_selected or run_all:
        try:
            with st.spinner("正在运行实验并逐组保存结果……"):
                st.session_state.last_experiment = api.run_experiment(
                    user_id,
                    run_all=run_all,
                    chunk_size=int(chunk_size),
                    top_k=int(top_k),
                    use_rerank=use_rerank,
                )
        except APIError as exc:
            st.error(str(exc))

    try:
        saved_runs = api.list_experiments(user_id)
    except APIError as exc:
        st.error(str(exc))
        saved_runs = []

    if st.session_state.last_experiment:
        latest = st.session_state.last_experiment
        by_id = {item["run_id"]: item for item in saved_runs}
        by_id[latest["run_id"]] = latest
        saved_runs = list(by_id.values())

    if not saved_runs:
        st.info("尚无实验结果。请先运行一组配置或完整矩阵。")
        return

    by_id = {item["run_id"]: item for item in saved_runs}
    selected_run_id = st.selectbox(
        "已保存实验",
        options=list(by_id),
        format_func=lambda run_id: _experiment_label(by_id[run_id]),
        key="saved_experiment_selector",
    )
    _render_experiment_result(by_id[selected_run_id])


def _render_experiment_result(run: dict[str, Any]) -> None:
    completed = int(run.get("completed_count", 0))
    total = int(run.get("total_count", 0))
    failed = int(run.get("failed_count", 0))
    st.progress(completed / total if total else 0.0)
    st.caption(
        f"状态：{run.get('status', 'unknown')} · 已完成 {completed}/{total} · 失败 {failed}"
    )

    for error in run.get("errors") or []:
        st.warning(
            f"配置 {error.get('configuration', {})} 失败：{error.get('message', '')}"
        )

    results = run.get("results") or []
    if not results:
        return
    views = build_experiment_views(results)

    st.markdown("#### 配置对比表")
    st.dataframe(views["comparison"], hide_index=True, use_container_width=True)

    first_chart, second_chart = st.columns(2)
    with first_chart:
        st.markdown("##### Chunk size vs Recall@k")
        st.line_chart(
            views["chunk_recall"],
            x="chunk_size",
            y="recall_at_k",
            color="配置",
        )
    with second_chart:
        st.markdown("##### Rerank vs MRR")
        st.bar_chart(views["rerank_mrr"], x="rerank", y="mrr")

    third_chart, fourth_chart = st.columns(2)
    with third_chart:
        st.markdown("##### Top-k vs Latency")
        st.line_chart(views["top_k_latency"], x="top_k", y="latency_ms")
    with fourth_chart:
        st.markdown("##### Quality vs Cost")
        if views["quality_cost"]:
            st.scatter_chart(
                views["quality_cost"],
                x="average_cost",
                y="quality_score",
                color="配置",
            )
        else:
            st.info("上游未返回 token 用量，暂无可绘制的费用数据。")

    recommendation = run.get("recommendation")
    if recommendation:
        st.markdown("#### 最佳配置推荐")
        st.success(
            "chunk_size={chunk_size}, top_k={top_k}, use_rerank={use_rerank}；"
            "质量分={quality_score:.4f}，平均延迟={average_latency_ms:.1f} ms。".format(
                **recommendation
            )
        )
        st.caption(recommendation.get("reason", ""))


def build_experiment_views(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Build stable table/chart rows without requiring pandas in application code."""

    comparison = []
    chunk_recall = []
    quality_cost = []
    for result in results:
        label = _configuration_label(result)
        comparison.append(
            {
                "chunk_size": result["chunk_size"],
                "top_k": result["top_k"],
                "rerank": result["use_rerank"],
                "Recall@k": result["recall_at_k"],
                "MRR": result["mrr"],
                "平均延迟(ms)": result["average_latency_ms"],
                "P95延迟(ms)": result["p95_latency_ms"],
                "平均费用": result.get("average_cost"),
                "质量分": result["quality_score"],
            }
        )
        chunk_recall.append(
            {
                "chunk_size": result["chunk_size"],
                "recall_at_k": result["recall_at_k"],
                "配置": f"k={result['top_k']}, rerank={result['use_rerank']}",
            }
        )
        if result.get("average_cost") is not None:
            quality_cost.append(
                {
                    "average_cost": result["average_cost"],
                    "quality_score": result["quality_score"],
                    "配置": label,
                }
            )

    rerank_mrr = [
        {
            "rerank": str(enabled),
            "mrr": _mean(
                [float(item["mrr"]) for item in results if item["use_rerank"] is enabled]
            ),
        }
        for enabled in (False, True)
        if any(item["use_rerank"] is enabled for item in results)
    ]
    top_k_latency = [
        {
            "top_k": top_k,
            "latency_ms": _mean(
                [
                    float(item["average_latency_ms"])
                    for item in results
                    if item["top_k"] == top_k
                ]
            ),
        }
        for top_k in (3, 5, 10)
        if any(item["top_k"] == top_k for item in results)
    ]
    return {
        "comparison": comparison,
        "chunk_recall": chunk_recall,
        "rerank_mrr": rerank_mrr,
        "top_k_latency": top_k_latency,
        "quality_cost": quality_cost,
    }


def _configuration_label(configuration: dict[str, Any]) -> str:
    return (
        f"chunk={configuration['chunk_size']}, k={configuration['top_k']}, "
        f"rerank={configuration['use_rerank']}"
    )


def _experiment_label(run: dict[str, Any]) -> str:
    return (
        f"{str(run['run_id'])[:8]} · {run.get('status', 'unknown')} · "
        f"{run.get('completed_count', 0)}/{run.get('total_count', 0)}"
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


if __name__ == "__main__":
    main()
