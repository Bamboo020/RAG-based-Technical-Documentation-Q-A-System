# 简化版 RAG 技术文档问答系统：项目规格

## 1. 项目目标

本项目旨在实现一个可本地或单机部署的简化版 RAG（Retrieval-Augmented Generation，检索增强生成）技术文档问答系统。用户可以将 PDF、Markdown 或 GitHub 仓库的 README 导入独立知识库，系统对文档进行解析、分块和向量化，并基于语义检索结果调用 OpenAI-compatible Chat API 生成带来源引用的回答。

项目重点是形成一条易于理解、验证和扩展的最小 RAG 链路，并提供基础的检索效果、响应延迟、token 用量和费用评估能力。系统面向开发、演示和小规模使用场景，不以高并发、大规模分布式部署或企业级权限治理为目标。

## 2. MVP 功能

### 2.1 文档导入

- 支持上传并导入文本型 PDF 文件，使用 PyMuPDF 提取文本及页码。
- 支持上传并导入 Markdown 文件，保留可定位来源的标题或行号信息。
- 支持通过公开 GitHub 仓库地址导入根目录 README；系统解析并记录仓库地址、分支或提交版本以及 README 路径。
- 对文件类型、大小、空内容、无效 GitHub 地址和下载失败提供明确错误信息。
- 记录文档导入状态，至少包括 `pending`、`processing`、`completed` 和 `failed`。
- 同一知识库内允许导入多篇文档；失败的导入不能产生可检索的残缺数据。

### 2.2 文档分块

- 支持 `256`、`512`、`1024` 三种 chunk size。
- chunk size 以所选 embedding tokenizer 的 token 数为统一计量标准；若实现受模型限制，必须在配置和界面中明确实际计量方式。
- 分块时允许少量重叠，以降低跨块语义丢失；默认重叠值由系统配置确定，且必须小于 chunk size。
- 每个 chunk 保留原始文档、页码或章节、块序号等来源元数据。
- 同一文档可按不同 chunk size 重新处理，但一次有效处理版本只使用一种 chunk size。

### 2.3 向量化与检索

- 使用 sentence-transformers 生成文本向量。
- 使用 PostgreSQL 与 pgvector 持久化向量并执行相似度检索。
- 查询必须限定在当前用户选择的知识库范围内，不能返回其他知识库的 chunk。
- 支持配置返回结果数量 `k`；检索结果包含相似度分数、文本片段和来源元数据。
- embedding 模型名称和向量维度通过配置确定，并在写入时校验维度一致性。

### 2.4 可选 rerank

- 支持通过配置启用或关闭 rerank；关闭时直接使用向量检索排序。
- 启用后，对向量检索候选集进行二次排序，再选取最终上下文。
- rerank 的模型、候选数量和最终返回数量可配置。
- rerank 不得改变知识库隔离范围，也不得引入新的文档候选。

### 2.5 带来源引用的问答

- 用户在指定知识库内提问，系统检索相关 chunk，并调用 OpenAI-compatible Chat API 生成回答。
- 回答必须附带来源引用；引用至少包含文档名称、页码或章节等可定位信息以及对应片段标识。
- 当检索证据不足时，提示无法从当前知识库可靠回答，避免无依据回答。
- 保存问题、最终回答、使用的检索结果、引用及基础调用统计，便于复现和评估。
- FastAPI 提供后端接口，Streamlit 提供最小可用交互界面。

### 2.6 简化多用户知识库隔离

- 使用简化用户标识区分用户，不实现复杂 JWT、组织架构或角色继承。
- 知识库必须关联唯一所有者；文档、chunk、问答和评估记录通过知识库归属进行隔离。
- 所有知识库相关读写接口必须显式携带或从简单认证上下文取得用户标识，并验证所有权。
- MVP 不支持知识库共享、跨用户授权和细粒度权限。

### 2.7 评估与统计

- 支持使用带标准相关文档或 chunk 标注的评估集计算 Recall@k 和 MRR。
- 记录文档处理、检索、rerank、模型生成和端到端延迟；统一使用毫秒。
- 记录 prompt token、completion token 和 total token；若上游 API 未返回 token 用量，应标记为未知，不做无依据估算。
- 根据配置的模型输入、输出单价计算单次与汇总费用；保存使用的币种、价格版本或计价时间。
- 提供按问答请求查看统计，以及知识库级的基础聚合统计。

## 3. 明确非目标

MVP 明确不包含以下内容：

- 不做 OCR；扫描版或纯图片 PDF 不保证可导入。
- 不做复杂 RBAC；不包含管理员、团队、角色、权限继承或知识库共享。
- 不做分布式任务；不引入 Redis、Celery 或独立任务调度集群。
- 不做多 Agent 运行时系统；不引入 LangGraph 或其他 Agent 编排框架。
- 不做混合检索；仅实现 pgvector 向量检索，不增加 BM25、全文检索或稀疏向量融合。
- 不使用 Qdrant 或其他独立向量数据库。
- 不实现复杂 JWT 认证体系。
- 不支持除 PDF、Markdown 和 GitHub README 之外的文档源。
- 不以高可用、跨区域部署和海量并发为目标。

## 4. 核心数据模型

以下为概念模型。具体 SQLAlchemy 字段可在实现阶段细化，但不得改变核心归属关系和隔离原则。所有主键建议使用 UUID，时间字段统一保存带时区时间。

### 4.1 User

简化用户身份。

| 字段 | 含义 |
| --- | --- |
| `id` | 用户唯一标识 |
| `external_id` | 调用方提供的唯一用户标识 |
| `display_name` | 可选显示名称 |
| `created_at` | 创建时间 |

### 4.2 KnowledgeBase

用户拥有的知识库，是数据隔离和检索过滤的基本边界。

| 字段 | 含义 |
| --- | --- |
| `id` | 知识库唯一标识 |
| `owner_id` | 所有者，关联 `User.id` |
| `name` | 知识库名称 |
| `description` | 可选描述 |
| `created_at`、`updated_at` | 创建与更新时间 |

约束：同一用户下知识库名称应唯一；任何查询必须同时校验 `owner_id`。

### 4.3 Document

一次导入的原始文档及其处理状态。

| 字段 | 含义 |
| --- | --- |
| `id` | 文档唯一标识 |
| `knowledge_base_id` | 所属知识库 |
| `source_type` | `pdf`、`markdown` 或 `github_readme` |
| `name` | 展示名称 |
| `source_uri` | GitHub 地址或受控的内部文件引用；不得暴露任意服务器路径 |
| `content_hash` | 内容哈希，用于识别重复内容 |
| `status` | `pending`、`processing`、`completed` 或 `failed` |
| `error_message` | 失败原因，可为空 |
| `chunk_size` | 本次有效处理使用的 `256`、`512` 或 `1024` |
| `metadata` | 页数、README 分支/提交、路径等 JSON 元数据 |
| `created_at`、`updated_at` | 创建与更新时间 |

### 4.4 DocumentChunk

可检索的文档分块。

| 字段 | 含义 |
| --- | --- |
| `id` | chunk 唯一标识 |
| `document_id` | 所属文档 |
| `knowledge_base_id` | 冗余保存所属知识库，便于强制过滤和索引 |
| `chunk_index` | 文档内块序号 |
| `content` | chunk 文本 |
| `token_count` | chunk token 数 |
| `embedding` | pgvector 向量 |
| `page_number` | PDF 页码，可为空 |
| `section` | Markdown 标题或其他章节信息，可为空 |
| `metadata` | 行号、字符区间等补充定位信息 |
| `created_at` | 创建时间 |

约束：`document_id + chunk_index` 唯一；向量维度必须与配置的 embedding 模型一致。

### 4.5 QuestionAnswer

一次完整问答请求及输出。

| 字段 | 含义 |
| --- | --- |
| `id` | 问答唯一标识 |
| `user_id` | 发起用户 |
| `knowledge_base_id` | 查询知识库 |
| `question` | 用户问题 |
| `answer` | 模型回答 |
| `retrieval_k` | 向量检索返回数量 |
| `rerank_enabled` | 是否启用 rerank |
| `status` | `completed` 或 `failed` |
| `created_at` | 创建时间 |

### 4.6 RetrievalResult

问答使用的候选及引用快照，保证后续可以复核当时结果。

| 字段 | 含义 |
| --- | --- |
| `id` | 结果唯一标识 |
| `question_answer_id` | 所属问答 |
| `chunk_id` | 命中的 chunk |
| `retrieval_rank` | 初始检索排名 |
| `retrieval_score` | 向量相似度分数 |
| `rerank_rank`、`rerank_score` | rerank 结果，可为空 |
| `used_as_context` | 是否进入最终上下文 |
| `citation_label` | 回答中使用的引用标识，可为空 |

### 4.7 UsageMetric

一次问答各阶段的性能与用量统计。

| 字段 | 含义 |
| --- | --- |
| `id` | 统计记录唯一标识 |
| `question_answer_id` | 所属问答 |
| `parse_latency_ms` | 解析延迟，通常用于导入统计，可为空 |
| `embedding_latency_ms` | embedding 延迟，可为空 |
| `retrieval_latency_ms` | 检索延迟 |
| `rerank_latency_ms` | rerank 延迟，可为空 |
| `generation_latency_ms` | 生成延迟 |
| `total_latency_ms` | 端到端延迟 |
| `prompt_tokens`、`completion_tokens`、`total_tokens` | token 用量，可为空 |
| `estimated_cost` | 按配置价格计算的费用，可为空 |
| `currency` | 费用币种，可为空 |
| `model_name` | Chat 模型名称 |
| `pricing_version` | 计价版本或计价时间，可为空 |

### 4.8 EvaluationCase 与 EvaluationResult

`EvaluationCase` 保存问题、所属知识库和标准相关文档或 chunk；`EvaluationResult` 保存一次评估运行中不同 `k` 值的命中排名、Recall@k、倒数排名、延迟及配置快照。MRR 在评估运行级对各问题倒数排名求平均。

核心关系如下：

```text
User 1 ── N KnowledgeBase 1 ── N Document 1 ── N DocumentChunk
  │                │
  │                ├── N QuestionAnswer 1 ── N RetrievalResult
  │                │                         └── 1 UsageMetric
  │                └── N EvaluationCase ── N EvaluationResult
  └── N QuestionAnswer
```

## 5. API 列表

API 统一使用 `/api/v1` 前缀。除健康检查外，知识库相关接口必须识别简化用户身份并执行所有权校验。错误响应保持统一结构，至少包含错误码和可读消息。

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| `GET` | `/health` | 服务与数据库健康检查 |
| `POST` | `/api/v1/users` | 创建或取得简化用户 |
| `POST` | `/api/v1/knowledge-bases` | 创建知识库 |
| `GET` | `/api/v1/knowledge-bases` | 列出当前用户的知识库 |
| `GET` | `/api/v1/knowledge-bases/{knowledge_base_id}` | 获取知识库详情 |
| `DELETE` | `/api/v1/knowledge-bases/{knowledge_base_id}` | 删除知识库及其关联数据 |
| `POST` | `/api/v1/knowledge-bases/{knowledge_base_id}/documents/upload` | 上传 PDF 或 Markdown，并指定 chunk size |
| `POST` | `/api/v1/knowledge-bases/{knowledge_base_id}/documents/github-readme` | 通过公开 GitHub 地址导入 README |
| `GET` | `/api/v1/knowledge-bases/{knowledge_base_id}/documents` | 列出文档及处理状态 |
| `GET` | `/api/v1/knowledge-bases/{knowledge_base_id}/documents/{document_id}` | 获取文档详情和导入状态 |
| `DELETE` | `/api/v1/knowledge-bases/{knowledge_base_id}/documents/{document_id}` | 删除文档及其 chunks |
| `POST` | `/api/v1/knowledge-bases/{knowledge_base_id}/retrieve` | 执行向量检索，可选 rerank |
| `POST` | `/api/v1/knowledge-bases/{knowledge_base_id}/questions` | 发起带来源引用的问答 |
| `GET` | `/api/v1/knowledge-bases/{knowledge_base_id}/questions/{question_answer_id}` | 获取问答、引用和用量统计 |
| `POST` | `/api/v1/knowledge-bases/{knowledge_base_id}/evaluation-cases` | 新增评估样例 |
| `POST` | `/api/v1/knowledge-bases/{knowledge_base_id}/evaluations` | 运行评估集，计算 Recall@k、MRR 和延迟 |
| `GET` | `/api/v1/knowledge-bases/{knowledge_base_id}/evaluations/{evaluation_id}` | 获取评估结果 |
| `GET` | `/api/v1/knowledge-bases/{knowledge_base_id}/metrics` | 获取延迟、token 和费用汇总 |

MVP 的文档处理可在 FastAPI 进程内同步执行或使用轻量后台任务；无论采用哪种方式，接口都通过 `Document.status` 暴露一致的处理状态，不引入分布式任务组件。

## 6. 项目目录结构

目标目录结构如下；这是后续实现的职责约定，本任务不创建这些业务文件。

```text
.
├── README.md
├── .env.example
├── alembic.ini
├── docker-compose.yml
├── docs/
│   └── PROJECT_SPEC.md
├── backend/
│   ├── alembic/
│   │   └── versions/
│   ├── app/
│   │   ├── api/             # FastAPI 路由与请求/响应模型
│   │   ├── core/            # 配置、日志和公共基础能力
│   │   ├── db/              # SQLAlchemy 会话与数据库初始化
│   │   ├── models/          # SQLAlchemy 数据模型
│   │   ├── schemas/         # Pydantic 公共数据结构
│   │   ├── services/        # 导入、分块、向量化、检索、问答和评估
│   │   └── main.py          # FastAPI 应用入口
│   ├── tests/
│   ├── Dockerfile
│   └── pyproject.toml
├── frontend/
│   ├── app.py               # Streamlit 应用入口
│   ├── pages/               # 导入、问答和评估页面
│   ├── tests/
│   ├── Dockerfile
│   └── requirements.txt
└── scripts/                 # 必要的本地开发与评估脚本
```

目录职责保持单一：API 层不直接实现检索或模型调用，业务流程放在 services；数据库实体与对外请求/响应结构分离；上传文件、模型文件、数据库数据和密钥均不进入版本控制。

## 7. 完成标准

MVP 在满足以下全部条件时视为完成：

1. Docker Compose 可启动 FastAPI、Streamlit 和启用 pgvector 扩展的 PostgreSQL，健康检查通过。
2. Alembic 能从空数据库创建全部核心表和必要的 pgvector 索引，并可正常执行升级。
3. 用户可创建独立知识库，并成功导入文本型 PDF、Markdown 和公开 GitHub README；失败导入有明确状态和错误信息。
4. 三种 chunk size（256、512、1024）均可选择，生成的 chunk 保留可验证的来源定位信息。
5. sentence-transformers 生成的向量可写入 pgvector，并能在指定知识库范围内完成 top-k 检索。
6. rerank 可通过配置启停；启用前后均保持用户和知识库隔离。
7. 问答接口与 Streamlit 界面均能返回基于检索上下文的回答及可定位来源引用；证据不足时明确说明。
8. 不同用户不能读取、检索、问答或删除彼此的知识库数据，并有自动化测试覆盖隔离行为。
9. 评估流程能基于标注数据计算 Recall@k 和 MRR，并能记录、展示检索/生成/总延迟、token 用量与费用。
10. 核心 API、文档解析、分块、检索、引用、指标计算和隔离逻辑具备必要的单元或集成测试，相关测试全部通过。
11. README 说明本地配置、启动、迁移、测试和基本使用方式，`.env.example` 不含真实密钥。
12. 仓库中不包含密钥、模型文件、数据库文件或用户上传文件，也不包含本规格列出的非目标功能。

