> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# ski_resort_rank — 滑雪场雪道精排与雪区打散造雪时效重排系统

面向周末雪友滑行需求与雪场运营调度的纯 Python 3.11 标准库精排与重排服务。系统按雪友滑行水平、单双板偏好、夜场时段与缆车排队耐受度完成雪道在线标准化与精排校准，并在严格半开 UTC 压雪/造雪/大风封道窗口约束下结合粉雪时效衰减加权与雪区/难度滑动窗口打散，输出可直接用于雪场大屏与移动端雪道推荐的终排单与审计快照。

## 核心模块

| 子包 | 职责 |
|---|---|
| `src/ski_resort_rank/skier_ctx_prep` | 雪友滑行等级（绿/蓝/黑/双黑）、单双板偏好、夜场时段、排队耐受度与海拔需求上下文解析校验 |
| `src/ski_resort_rank/slope_welford_norm` | 雪道落差、坡度、新雪深度、缆车实时排队时长与基站海拔的 Welford 单趟在线标准化 |
| `src/ski_resort_rank/powder_fine_ranker` | 交叉特征精排打分、平移稳定 LogSumExp/Softmax、温度缩放概率校准与越界需求拒识 |
| `src/ski_resort_rank/zone_diversity_mix` | 东坡/北壁/公园/林间雪区与难度滑动窗口防连屏打散，最大余额法精确配额守恒分摊 |
| `src/ski_resort_rank/groom_window_rerank` | 压雪/造雪/大风封道半开 UTC 时间窗强降权裁剪、粉雪新鲜度衰减加权与动态批拼装一致性 |
| `src/ski_resort_rank/slope_policy_vault` | SQLite WAL 乐观锁权重/封道策略发布、回滚与规范载荷哈希缓存失效广播 |
| `src/ski_resort_rank/snow_calibration` | 固定雪道目录流式积雪遥测校准：量纲/乱序/分批不变的 Welford 统计、撤回与迟到缺口审计、跨区雪质聚合及回执可核对发布 |
| `src/ski_resort_rank/ski_rank_journal` | 终排单装配、雪区连屏与封道合规核验、策略绑定缓存与原子 JSON 归档 |

## 本地快速启动

环境要求：Python 3.11+（零第三方依赖，无需执行 pip 安装）。

```bash
# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 演示常规周末雪道精排与打散导出
PYTHONPATH=src python3 -m ski_resort_rank.cli demo

# 演示脏数据、封道冲突与越界请求降级演练
PYTHONPATH=src python3 -m ski_resort_rank.cli degraded

# 启动 HTTP 服务（默认 0.0.0.0:8000）
PYTHONPATH=src python3 -m ski_resort_rank.server --host 0.0.0.0 --port 8000
```

## Docker Compose 运行

```bash
docker compose up --build -d
curl -s http://127.0.0.1:18907/healthz
curl -s http://127.0.0.1:18907/routes
```

## CLI 子命令

- `demo`：加载样例雪道目录与周末雪友请求，完成完整精排、封道重排、雪区打散并导出 JSON 审计单。
- `degraded`：加载含错位封道窗、超大偏移遥测、常量列与非雪季越界需求的脏数据，输出降级与拒识核验结果。
- `rank`：按指定请求文件、雪道目录、评估 UTC 时间戳与配额槽位数执行重排。
- `policy-publish`：使用 `expected_version` 乐观锁发布新版本重排策略并刷新下游缓存。
- `policy-rollback`：回滚至历史策略版本并触发全局策略哈希失效。
- `snow-calibration-publish`：从固定雪道目录流式折叠积雪观测（支持混量纲、乱序分批、撤回），经现有乐观锁发布入口写入校准依据并返回可核对发布回执。
- `audit`：输出当前策略版本、缓存失效计数、校准依据指纹与最近一次终排单审计摘要。

## HTTP API 端点

- `GET /healthz`：健康检查与当前激活策略版本/哈希状态（含校准依据绑定指纹）。
- `GET /routes`：服务路由与可用操作清单。
- `POST /api/slopes/rank`：执行单条或批量雪友请求的雪道精排、封道重排与雪区打散（响应含 `calibration_binding` 依据指纹）。
- `POST /api/policy/publish`：基于乐观锁版本号发布新策略快照。
- `POST /api/policy/rollback`：回滚到目标历史策略版本。
- `POST /api/calibration/publish`：流式接收积雪观测批次并发布带回执的校准修订；过期 `expected_version` 返回 409。
- `GET /api/audit/journal`：读取当前策略绑定的终排审计日志摘要。

## 文档索引

- [系统设计文档](docs/DESIGN.md)
- [数据契约与算法规范](docs/SPEC.md)
