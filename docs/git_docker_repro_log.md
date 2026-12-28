# Git & Docker 踩坑与复现记录

> 用于记录本机（Windows + 24 GB 内存 + 独立显卡）在 Git/GitHub 协作、Docker 镜像构建、卷挂载与 GPU 透传过程中的真实数据与排错复盘，便于复试展示工程落地能力。

## 1. 基础环境快照

| 项目 | 记录值 |
| --- | --- |
| 操作系统 | Windows (WSL2 后端) |
| 内存 / 显卡 | 24 GB RAM / 独立显卡（填写型号与显存） |
| Python 版本 | |
| Git 版本 | |
| Docker Desktop 版本 | |

## 2. Docker 镜像构建与体积记录

| 阶段 / 镜像标签 | 构建耗时（首次 / 二次缓存命中） | 镜像体积 (`docker images`) | 优化手段 |
| --- | --- | --- | --- |
| `recsys-ir-hybrid:cpu` (初版) | | | |
| `recsys-ir-hybrid:cpu` (分层优化后) | | | 先拷 `requirements.txt`，加 `.dockerignore` |
| `recsys-ir-hybrid:gpu` (可选) | | | 模型缓存改用 Named Volume 挂载 |

## 3. 离线评测与硬件耗时对比

| 配置模式 | Dense 后端 | 是否重排 | Recall@5 | MRR@5 | nDCG@5 | P50 / P95 延迟 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| CPU 基础版 | `hashing` | 否 | | | | |
| CPU + BGE | `sentence_transformer` | 否 | | | | |
| GPU + Rerank | `sentence_transformer` | 是 | | | | |

## 4. 踩坑与排错日志

### 坑 1：Git 大文件 / 缓存误提交
- **现象**：
- **原因**：
- **解决命令与验证**：

### 坑 2：Windows WSL2 挂载性能 / CRLF 换行符
- **现象**：
- **原因**：
- **解决命令与验证**：

### 坑 3：GPU 透传 / 显存 OOM / 内存上限
- **现象**：
- **原因**：
- **解决命令与验证**：
