# 运维手册

## 启动与迁移

首次启动前复制 `.env.example` 为 `.env` 并填写占位值。Compose 中的 `migration`
服务会在 PostgreSQL 健康后执行 `alembic upgrade head`，迁移成功后才启动 API：

```bash
docker compose config
docker compose up --build -d
docker compose ps
```

`GET /health` 只表示进程存活；`GET /ready` 会同时检查数据库连接、数据库是否位于
Alembic head，以及 embedding 模型是否已加载。Compose 使用 `/ready` 判定 API 健康。

主机直接运行时仍需手动执行：

```bash
alembic upgrade head
uvicorn app.main:app --reload
```

API 启动时会把上次进程中断遗留的 `pending`/`processing` 文档标记为 `failed`，并清理
它们的不完整 chunks。失败文档可重新上传。

文档导入使用 FastAPI 进程内后台任务，完整实验矩阵在发起请求中同步执行。这符合当前
单机 MVP 范围，但不提供跨进程队列、自动重试、任务取消或断点续跑。不要把当前部署直接
用于高并发或需要任务持久化的场景。

`X-User-ID` 是演示环境的简化身份边界，只负责验证用户存在和数据所有权，不是不可伪造的
认证凭证。Compose 默认只把 API 和 Streamlit 绑定到 `127.0.0.1`；如需暴露到不可信网络，
必须先在反向代理或应用层接入真实认证，并由可信组件注入用户身份。

embedding 层会把超过模型最大序列长度的 chunk 切成内部窗口，分别编码后取均值，避免
sentence-transformers 静默截断长 chunk。升级该逻辑或更换同维度模型后，可在已有备份基础上
原子重算全部已存向量：

```bash
docker compose run --rm api python -m scripts.reembed_chunks
```

也可通过 `--knowledge-base-id UUID` 只处理一个知识库。模型维度与数据库列维度不一致时脚本会拒绝执行。

迁移 `20260719_0005` 为 `chunks.embedding` 创建使用 `vector_cosine_ops` 的 HNSW 索引。
升级后可确认索引存在：

```bash
docker compose exec postgres psql -U rag -d rag -c \
  "SELECT indexname, indexdef FROM pg_indexes WHERE indexname = 'ix_chunks_embedding_hnsw';"
```

## 数据库备份与恢复演练

下面的脚本通过正在运行的 Compose `postgres` 服务创建 PostgreSQL custom archive，
并立即使用 `pg_restore --list` 校验。默认备份写入被 Git 忽略的 `backups/`：

```bash
python -m scripts.database_backup backup
```

输出会包含绝对路径、SHA-256 和 archive entry 数。应将备份与校验值复制到项目目录以外、
具有访问控制和保留策略的存储中；仓库内的备份不能替代异地备份。

恢复演练只会创建随机命名的临时数据库，不会覆盖应用数据库；校验 Alembic 版本表后，
无论成功或失败都会尝试删除临时数据库：

```bash
python -m scripts.database_backup restore-drill backups/rag_YYYYMMDD_HHMMSS.dump
```

正式恢复属于破坏性操作，本脚本刻意不提供覆盖现有数据库的选项。正式恢复前应停止写入、
再次备份当前数据库，并由操作者明确选择新的目标数据库或维护窗口。

## 评测数据初始化

初始化器会创建或复用专用评测用户和知识库，将 `README.md` 与
`docs/PROJECT_SPEC.md` 按 256、512、1024 三种 chunk size 建立索引，并生成带真实
知识库 UUID 的 `eval_data/questions.local.json`：

```bash
docker compose --profile tools run --rm evaluation-bootstrap
```

如需从 UI 运行实验，将 `EVALUATION_DATASET_PATH` 指向
`eval_data/questions.local.json` 后重启 API。该本地文件被 Git 忽略，模板数据不再依赖
仓库中的占位 UUID。

答案质量判分默认关闭，避免评测在不知情时产生额外模型调用和费用。显式启用 CLI 判分：

```bash
python -m scripts.run_evaluation eval_data/questions.local.json --judge-answers
```

也可设置 `EVALUATION_JUDGE_ENABLED=true` 让实验 API 启用判分，并通过
`EVALUATION_JUDGE_MODEL` 选择独立 judge 模型。评分维度和解释见
[ANSWER_QUALITY_EVALUATION.md](ANSWER_QUALITY_EVALUATION.md)。

## 可选访问令牌

- `GITHUB_TOKEN`：读取 GitHub README 时发送 Bearer token，可提高 API 限额并支持令牌有权访问的仓库。
- `HF_TOKEN`：下载受限 Hugging Face 模型时使用。

不要把真实令牌提交到仓库。`.env.example` 只保留空占位值。

## 发布前检查

```bash
python -m pip check
python -m scripts.validate_eval_data eval_data/questions.json
ruff check app ui scripts tests alembic
pytest --cov --cov-report=term-missing
docker compose config
docker compose build
docker compose up -d
docker compose ps
```

CI 会执行依赖一致性、真实 PostgreSQL migration、评测数据结构、测试、Compose 配置与
容器构建检查。分支保护、CI Secrets 和仓库成员权限属于 GitHub 网站设置，不由本地脚本修改。
