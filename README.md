# RAG 技术文档问答系统

这是一个简化版 RAG 技术文档问答系统。当前仓库已完成本地开发环境和基础数据库模型，包含 FastAPI 后端入口、Streamlit 前端入口、支持 pgvector 的 PostgreSQL、健康检查以及 Alembic 迁移。

## 当前范围

- `GET /health` 返回 `{"status": "ok"}`。
- Streamlit 提供演示用户、知识库、文档导入/状态管理和带引用的问答界面。
- Docker Compose 编排 API、Streamlit 和 PostgreSQL 三个服务。
- 已建立 `app/`、`ui/` 和 `tests/` 的基础目录职责。
- 已定义用户、知识库、文档、分块、问答日志和评估结果数据表。
- 已提供启用 pgvector extension 的初始 Alembic 迁移。
- 已提供 PDF、Markdown 和公开 GitHub README 的统一文档加载器。
- 已实现基于 embedding tokenizer 计数的结构感知文本分块。
- 已实现 sentence-transformers 批量向量化及 pgvector chunk 持久化。
- 已实现按用户和知识库隔离的 pgvector cosine-distance 向量检索。
- 已实现基于 cross-encoder 的可选 rerank。
- 已实现完整问答 API，包含检索、可选 rerank、结构化答案生成、引用校验、分阶段 metrics、费用估算及 `qa_logs` 持久化。

完整项目约束参见 [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md)。

## 环境要求

- Docker 及 Docker Compose（推荐）
- Python 3.11 或更高版本（直接在主机运行时）

## Docker Compose 启动

复制示例配置，并按需替换占位值：

```bash
cp .env.example .env
docker compose config
docker compose up --build
```

Compose 会先等待 PostgreSQL 健康并自动执行 `alembic upgrade head`，迁移成功后才启动 API。
启动后 API 存活检查位于 `http://127.0.0.1:8000/health`，包含数据库、迁移版本和 embedding
模型检查的就绪端点位于 `http://127.0.0.1:8000/ready`；Streamlit 位于
`http://127.0.0.1:8501`。PostgreSQL 仅在 Compose 内部网络开放，不映射到主机端口。

停止服务：

```bash
docker compose down
```

数据保存在 Compose 命名卷 `postgres_data` 中。备份、恢复演练、评测初始化和发布前检查见
[运维手册](docs/OPERATIONS.md)。

## 数据库迁移

在已配置 `DATABASE_URL` 且 PostgreSQL 可访问的环境中运行：

```bash
alembic upgrade head
```

迁移会启用 `vector` extension、创建六张数据表，按 `EMBEDDING_DIMENSION` 将
`chunks.embedding` 收紧为固定维度，创建余弦检索 HNSW 索引，并通过组合外键保证
冗余的用户、知识库和文档归属一致。修改维度配置后需要通过新的数据库迁移同步列类型。
回退初始迁移可运行：

```bash
alembic downgrade base
```

## 主机直接运行

建议使用独立虚拟环境：

```bash
python -m venv .venv
```

激活虚拟环境后安装 CPU 版 PyTorch，并使用统一约束安装项目与测试依赖：

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.9.1+cpu"
python -m pip install -c constraints.txt -e ".[dev]"
```

如在主机上运行 API，请将 `DATABASE_URL` 中的数据库主机名从 `postgres` 改为
`localhost`，并在当前 shell 中加载 `.env` 配置。API 启动时会加载
`EMBEDDING_MODEL`，并校验模型输出维度、`EMBEDDING_DIMENSION` 和数据库列维度一致。

## 启动后端

```bash
uvicorn app.main:app --reload
```

访问 `http://127.0.0.1:8000/health`，预期响应：

```json
{"status": "ok"}
```

## 启动前端

前端只通过 FastAPI 访问数据。主机运行时默认连接
`http://127.0.0.1:8000`；如 API 位于其他地址，请设置 `API_BASE_URL`：

```bash
streamlit run ui/streamlit_app.py
```

在界面中先创建或选择演示用户，再创建并选择知识库。文档管理页支持上传
PDF/Markdown 或输入公开 GitHub 仓库 URL，并可查看处理状态、chunk 数量及删除
文档；知识库问答页可配置 `candidate_k`、`final_k` 和 rerank，展示答案、引用原文、
来源位置、延迟、token 与估算费用。Docker Compose 会自动将 Streamlit 指向
`api` 服务；可通过 `STREAMLIT_API_BASE_URL` 覆盖该地址。

## 运行测试

```bash
pytest
```

发布前的静态检查和覆盖率门禁：

```bash
ruff check app ui scripts tests alembic
pytest --cov --cov-report=term-missing
```

普通本地测试会跳过真实 PostgreSQL 用例。CI 会在迁移后的 pgvector 数据库上设置
`TEST_DATABASE_URL`，验证向量写入、余弦检索、用户/知识库隔离、组合归属约束和 HNSW
索引。需要在主机手动运行时，应将该变量指向专用测试数据库，不要使用生产数据库。

## 文档加载器

加载器位于 `app.services.loaders`，统一返回 `ParsedDocument` 和带来源定位
信息的 `ParsedSection`。本地 PDF、Markdown 可传入文件路径或字节；公开 GitHub
仓库通过仓库 URL 加载默认分支的 README。

```python
from app.services.loaders import LoaderFactory

document = LoaderFactory.create("markdown").load("examples/sample.md")
```

## 文本分块

分块器位于 `app.services.chunking`，接收加载器返回的 `ParsedDocument` 和所选
embedding 模型的 tokenizer。支持 `256/32`、`512/64`、`1024/128` 三组
chunk size/overlap 配置；不同页或标题章节不会混入同一个 chunk。

```python
from sentence_transformers import SentenceTransformer

from app.services.chunking import StructureAwareTextSplitter

model = SentenceTransformer("your-embedding-model")
chunks = StructureAwareTextSplitter(
    model.tokenizer,
    chunk_size=512,
).split_document(document)
```

## Embedding 与 chunk 持久化

`SentenceTransformerEmbeddingProvider` 支持批量生成普通 Python 向量；
`ChunkEmbeddingService` 将一个文档的 `TextChunk` 整批向量化，并通过
`ChunkRepository` 原子删除该文档的旧 chunks、写入新 chunks。模型名只从
`EMBEDDING_MODEL` 配置选择，向量维度由 `EMBEDDING_DIMENSION` 统一约束。
超过模型最大序列长度的 chunk 会先按模型容量拆为内部窗口，窗口向量取均值后再保存，
不会把原始 chunk 内容截断。

```python
from app.repositories.chunks import ChunkRepository
from app.services.chunk_embeddings import ChunkEmbeddingService
from app.services.embeddings import get_embedding_provider

provider = get_embedding_provider()
repository = ChunkRepository(db, embedding_dimension=provider.dimension)
service = ChunkEmbeddingService(provider, repository)
service.embed_and_store(
    chunks,
    user_id=user_id,
    knowledge_base_id=knowledge_base_id,
    document_id=document_id,
)
```

## 文档导入 API

文档接口使用 `X-User-ID` 请求头执行用户与知识库隔离。上传接口接受 multipart
字段 `knowledge_base_id`、`chunk_size` 和 `file`，支持 `.pdf`、`.md`、
`.markdown`，单文件上限为 10 MiB。GitHub 接口接受 JSON：

```json
{
  "knowledge_base_id": "knowledge-base-uuid",
  "repository_url": "https://github.com/owner/repository",
  "chunk_size": 512
}
```

可用接口如下：

- `POST /api/v1/documents/upload`
- `POST /api/v1/documents/github`
- `GET /api/v1/documents`（可选 `knowledge_base_id` 查询参数）
- `GET /api/v1/documents/{id}`
- `DELETE /api/v1/documents/{id}`

文档列表和详情响应包含只读字段 `chunk_count`，供 API 客户端展示已生成的
chunk 数量。

导入记录依次进入 `pending`、`processing`，成功后为 `ready`；解析、切分或
向量化失败时为 `failed`，原因保存在 `error_message`。同一知识库内按原始内容
SHA256 拒绝重复文档。

## 向量检索 API

检索接口使用 `X-User-ID` 请求头，并只查询该用户拥有的指定知识库。`candidate_k`
默认为 `20`，`final_k` 默认为 `5`，两者允许范围均为 `1` 到 `100`。`rerank=false`
且 `final_k` 不得大于 `candidate_k`。`rerank=false` 时按向量分数返回前 `final_k`
个结果；`rerank=true` 时使用 `RERANK_MODEL` 指定的
cross-encoder 对候选 chunk 批量打分，并按 `rerank_score` 返回前 `final_k` 个结果：

```http
POST /api/knowledge-bases/{knowledge_base_id}/retrieve
Content-Type: application/json
X-User-ID: user-uuid

{
  "query": "如何配置数据库迁移？",
  "candidate_k": 20,
  "final_k": 5,
  "rerank": true
}
```

响应包含 chunk、文档、正文、页码或标题以及 `vector_score`。启用 rerank 时还会返回
`rerank_score`，并通过 `X-Rerank-Ms` 响应头及应用日志记录本次 rerank 毫秒耗时。

## 带来源引用的答案生成

`app.services.generation.AnswerGenerationService` 接收问题和本次检索得到的 chunks，要求 Chat API
返回 `answer`、`claims`、`citations` 和 `insufficient_context`。每个 claim 通过
`citation_chunk_ids` 关联证据；服务端只保留 chunk ID 属于本次检索结果且 quote 可在对应正文中精确找到的引用，
并补充文档名、页码和标题。空上下文、模型报告上下文不足、或没有可验证的 claim/引用时统一拒答。

生成服务内部同时计算 `citation_validity`（有效引用占比）、`citation_coverage`（有有效引用的事实 claim 占比）
和两者乘积 `grounding_score`。

## 完整问答 API

问答接口使用 `X-User-ID` 校验知识库所有权，并串联问题 embedding、pgvector 检索、可选 rerank、
带引用答案生成和日志持久化：

```http
POST /api/v1/qa/query
Content-Type: application/json
X-User-ID: user-uuid

{
  "knowledge_base_id": "knowledge-base-uuid",
  "question": "如何配置数据库迁移？",
  "candidate_k": 20,
  "final_k": 5,
  "use_rerank": true
}
```

响应包含 `answer`、`citations`、`insufficient_context`、`retrieval_results` 和 `metrics`。
`metrics` 记录 embedding、检索、rerank、生成与总耗时，以及上游 Chat API 返回的输入/输出 token 数。
费用按以下环境变量配置的每百万 token 单价估算：

- `MODEL_INPUT_COST_PER_1M`
- `MODEL_OUTPUT_COST_PER_1M`

上游未返回 token 用量时，对应用量与 `estimated_cost` 为 `null`，不会无依据估算。检索结果为空时直接返回
`insufficient_context=true`，不会调用 Chat API。每次成功完成的问答会将问题、答案、引用和完整 metrics
写入 `qa_logs`。

## 离线评估

离线评估复用完整问答链路，按 `questions.json` 中的标准来源计算
`HitRate@k`、`Recall@k` 和 MRR，并汇总总延迟、已知费用、拒答准确率及引用指标。
相关性判断要求文档名一致；标注了页码或标题时也必须一致，关键词只作为数据集中的辅助信息。
运行结果以配置和指标快照写入 `evaluation_results`：

答案质量 judge 可选评价生成答案与 `reference_answer` 的正确性、完整性、相关性和忠实性；
默认关闭以避免产生额外模型调用和费用。评分口径见
[答案质量评估方案](docs/ANSWER_QUALITY_EVALUATION.md)。首次运行前可生成真实知识库和本地评测集：

```bash
docker compose --profile tools run --rm evaluation-bootstrap
```

```bash
python -m scripts.run_evaluation eval_data/questions.json \
  --chunk-size 512 \
  --top-k 5 \
  --use-rerank
```

需要答案质量判分时显式追加 `--judge-answers`，或设置
`EVALUATION_JUDGE_ENABLED=true` 启用实验 API 的 judge。

`chunk_size` 会限制本次检索使用对应大小的 chunks。费用仅对具有上游 token usage
的请求取平均；全部费用未知时 `average_cost` 为 `null`。

## 实验矩阵与结果页

Streamlit 的“实验矩阵”页支持运行一组配置，或运行以下完整 18 组组合：

- `chunk_size`: `256`、`512`、`1024`
- `top_k`: `3`、`5`、`10`
- `use_rerank`: `false`、`true`

评测数据路径由 `EVALUATION_DATASET_PATH` 配置，默认是
`eval_data/questions.json`。其中引用的知识库必须属于当前用户。运行前会校验评测集涉及的每个
知识库都存在目标 chunk size 的真实索引；缺少任何一套索引时会拒绝运行，不会使用其他大小的
chunks 替代。同一份文档内容可以分别以三种 chunk size 导入，同一 chunk size 下仍会去重。

运行进度和每组结果会逐步写入 `evaluation_results`。结果页展示配置对比表、
chunk size vs Recall@k、rerank vs MRR、top-k vs latency、quality vs cost，
并按质量优先、已知费用和延迟依次打破平局来推荐配置。相关接口为：

- `POST /api/experiments`
- `GET /api/experiments`
- `GET /api/experiments/{run_id}`

完整矩阵会同步执行 18 组实验，耗时取决于评测问题数量和模型响应速度；每完成一组都会保存进度，
无需 Redis 或任务队列。升级已有数据库后请先运行 `alembic upgrade head`，以允许同一文档建立
多种 chunk size 的独立索引。

## 项目结构

```text
app/                  FastAPI 后端包
  api/                API 路由预留目录
  repositories/       数据访问预留目录
  services/           业务服务预留目录
ui/                   Streamlit 前端
tests/                pytest 测试
alembic/              数据库迁移环境与版本脚本
alembic.ini           Alembic 配置
Dockerfile            API 与 Streamlit 共用镜像
requirements.txt      容器运行时直接依赖
constraints.txt       本地、CI 与容器统一版本约束
docker-compose.yml    本地三服务编排
docs/PROJECT_SPEC.md  项目规格
```
