# RecSys / IR 混合检索与重排复现项目

面向考研复试展示与轻量工程落地的中文信息检索最小闭环项目：
**防泄漏切分 + BM25 稀疏召回 + 稠密向量召回 + RRF 融合 + 可选 Cross-Encoder 重排 + 离线指标/延迟统计 + Bad Case 归因 + Streamlit 本地 Demo + Docker 双模式复现**。

## 1. 目录结构

```text
.
├── .github/workflows/ci.yml   # GitHub Actions 轻量单测与代码规范检查
├── configs/base.yaml          # 检索、重排、评测统一配置
├── data/
│   ├── sample/                # 内置中文样例语料（CI 与快速验证用）
│   ├── raw/                   # 原始大语料目录（已 .gitignore，Docker 挂载）
│   └── splits/                # 防泄漏切分产物
├── src/
│   ├── data/                  # 数据加载与防泄漏分组切分
│   ├── retrieval/             # BM25、Dense 向量召回、RRF 融合
│   ├── rerank/                # 可选 Cross-Encoder 重排（支持显存 OOM 回退 CPU）
│   ├── eval/                  # Recall@K / MRR@K / nDCG@K / 延迟统计 / Bad Case 导出
│   └── pipeline.py            # 端到端混合检索管线
├── scripts/
│   ├── prepare_data.py        # 执行防泄漏切分
│   └── run_eval.py            # 执行离线评测并导出 reports/
├── app/demo.py                # Streamlit 本地交互 Demo
├── tests/                     # 轻量单元测试
├── reports/                   # 评测指标 JSON 与 Bad Case CSV/MD 输出
├── docs/git_docker_repro_log.md
├── Dockerfile
├── docker-compose.yml         # CPU 基础版（默认）
└── docker-compose.gpu.yml     # GPU 扩展覆写版（按需叠加）
```

## 2. 本地快速运行（Windows PowerShell）

```powershell
# 1. 创建并激活虚拟环境
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. 安装基础依赖并复制环境变量模板
pip install -r requirements.txt
Copy-Item .env.example .env

# 3. 运行单元测试与代码检查
pytest -q
ruff check src scripts tests app

# 4. 执行防泄漏切分与离线评测
python scripts/prepare_data.py --config configs/base.yaml
python scripts/run_eval.py --config configs/base.yaml

# 5. 启动本地 Web Demo
streamlit run app/demo.py
```

> 如需启用真实中文语义向量（`BAAI/bge-small-zh-v1.5`）与 Cross-Encoder 重排（`BAAI/bge-reranker-base`）：
> 1. 安装 `pip install -r requirements-gpu.txt`（按本地 CUDA 版本安装对应 `torch`）。
> 2. 在 `.env` 中设置 `DENSE_BACKEND=sentence_transformer`、`ENABLE_RERANK=true`。

## 3. Docker 一键复现

### 3.1 CPU 基础版（默认，不强绑 GPU）
```powershell
# 构建并启动 Web Demo（访问 http://localhost:8501）
docker compose up --build

# 一次性运行离线评测（结果写入宿主机 ./reports/）
docker compose --profile eval run --rm eval
```

### 3.2 GPU 扩展版（仅在已配置 NVIDIA 驱动 + WSL2 GPU 时使用）
```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

## 4. 建议 Git 提交节奏
1. `chore: init repo skeleton, gitignore, env template and ci`
2. `feat(retrieval): add bm25, dense retriever and rrf fusion`
3. `feat(rerank,eval): add optional cross-encoder, metrics and badcase export`
4. `feat(app): add local streamlit demo`
5. `build(docker): add cpu dockerfile, compose and gpu override`
