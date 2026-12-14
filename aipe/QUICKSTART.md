# 启动翻译服务

准备好 Docker、Docker Compose 和项目允许使用的模型服务。以下命令从仓库根目录开始。已有 `.env` 时保留原配置。

```sh
cd aipe
mkdir -p data
cp -n .env.example .env
```

第一次构建时，`data/` 应为空。Dockerfile 会把这个目录复制到镜像中，Compose 会在服务运行时挂载同一目录。构建完成后再放入项目文件。以后重新构建前，也要将机密文件移出构建目录。

在 `.env` 里分别填写翻译模型的 `LLM_API_KEY`、`LLM_BASE_URL` 和向量模型的 `EMBEDDING_API_KEY`、`EMBEDDING_BASE_URL`。核对模型名称、向量维度和项目允许使用的外部服务。不要提交密钥。

## 确认 API 可以访问

```sh
docker compose up -d
docker compose ps
curl -fsS http://localhost:8000/api/v1/health
```

在响应中找到 `"status":"ok"` 后，打开[交互式文档](http://localhost:8000/docs)。如果服务刚启动还连不上，运行 `docker compose logs --tail=50 api` 查看启动日志。

健康检查只验证 API 能否响应。第一次接入项目时，先[创建项目配置](docs/OPERATIONS.md#add-a-project-profile)，再按[接口说明](API.md)准备语料、术语和风格指南，用一条获准使用的样例核对检索和翻译结果。

## 从已有快照恢复译例（可选）

仓库不附带客户快照。只有在你持有获授权的 Qdrant 快照、确认版本兼容且目标集合为空时，才需要下面这一步。已有数据先备份，避免覆盖。

把快照放在当前 `aipe/` 目录，示例文件名为 `yanyun_0512.snapshot`。把两条命令中的 `yanyun_corpus` 换成 `.env` 里的 `QDRANT_COLLECTION`。这里使用 [Qdrant 的文件上传恢复接口](https://api.qdrant.tech/api-reference/snapshots/recover-from-uploaded-snapshot)。

```sh
curl -fsS -F 'snapshot=@yanyun_0512.snapshot' 'http://localhost:6333/collections/yanyun_corpus/snapshots/upload?priority=snapshot'
curl -fsS http://localhost:6333/collections/yanyun_corpus
```

检查集合状态和数据量，再试一次检索。迁移到另一台机器时，还要单独恢复 `data/` 下的文件和进度记录，并在新环境配置密钥。
