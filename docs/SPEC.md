# ski_resort_rank 数据契约与算法规范

## 1. 核心数据对象契约

### 1.1 雪友上下文 (`SkierContext`)
| 字段 | 类型 | 约束与默认值 |
|---|---|---|
| `request_id` | `str` | 非空请求标识 |
| `skier_id` | `str` | 非空雪友标识 |
| `skill_level` | `str` | 枚举：`green` / `blue` / `black` / `double_black` |
| `gear_type` | `str` | 枚举：`ski` / `snowboard` |
| `session_slot` | `str` | 枚举：`morning` / `midday` / `night` |
| `max_wait_min` | `float` | 缆车排队最大耐受分钟数，范围 `[1.0, 90.0]` |
| `target_elevation_m` | `float` | 期望滑行海拔（米），用于包络校验 |
| `target_pitch_deg` | `float` | 期望坡度（度），用于包络校验 |
| `requested_utc` | `str` | ISO-8601 UTC 时间戳，如 `2026-12-06T01:30:00Z` |
| `preferred_zones` | `tuple[str, ...]` | 可选偏好雪区：`east_bowl` / `north_wall` / `terrain_park` / `glade_trees` |
| `requested_slots` | `int` | 终排单目标条数，范围 `[1, 20]` |

### 1.2 雪道遥测条目 (`SlopeFeatureRecord`)
| 字段 | 类型 | 说明 |
|---|---|---|
| `slope_id` | `str` | 雪道唯一编号 |
| `name` | `str` | 雪道名称 |
| `zone` | `str` | 所属雪区：`east_bowl` / `north_wall` / `terrain_park` / `glade_trees` |
| `difficulty` | `str` | 雪道难度：`green` / `blue` / `black` / `double_black` |
| `vertical_drop_m` | `float` | 垂直落差（米） |
| `pitch_deg` | `float` | 平均坡度（度） |
| `fresh_powder_cm` | `float` | 新雪/粉雪厚度（厘米） |
| `chairlift_wait_min` | `float` | 实时缆车排队时长（分钟） |
| `base_elevation_m` | `float` | 雪道基站海拔（米） |
| `catwalk_ratio` | `float` | 平缓联络道占比 `[0.0, 1.0]`，单板长联络道降权依据 |
| `night_lit` | `bool` | 是否具备夜场照明 |
| `last_groomed_utc` | `str` | 最近一次压雪或降雪统计 UTC 时间 |

### 1.3 封道时间窗 (`ClosureWindow`)
| 字段 | 类型 | 说明 |
|---|---|---|
| `window_id` | `str` | 封道单号 |
| `slope_id` | `str` | 目标雪道编号 |
| `reason` | `str` | `snowcat_grooming` / `snowmaking_lance` / `ridge_wind_hold` / `rail_reshaping` / `avalanche_control` |
| `start_utc` | `str` | 窗口起始 UTC 时间（包含） |
| `end_utc` | `str` | 窗口结束 UTC 时间（不包含） |
| `severity` | `str` | `hard_close`（裁剪或极低分降权）或 `soft_demote`（系数降权） |

## 2. 数学公式与数值容差

### 2.1 Welford 单趟在线均值与方差标准化
对每个数值特征序列 $x_1, \dots, x_n$：
$$\delta_k = x_k - \mu_{k-1}, \quad \mu_k = \mu_{k-1} + \frac{\delta_k}{k}, \quad M_{2,k} = M_{2,k-1} + \delta_k (x_k - \mu_k)$$
总体方差 $\sigma^2 = M_{2,n} / n$（当 $n \ge 1$）。若 $\sigma \le 10^{-12}$，判定为常量特征，标准化结果固定输出 $z_i = 0.0$ 并记录 `CONSTANT_FEATURE`；否则 $z_i = (x_i - \mu_n) / \sigma$。在叠加 $+10^5$ 常量偏移时，方差相对误差需低于 $10^{-9}$。

### 2.2 最大值平移 LogSumExp 与温度缩放 Softmax
给定 logits 向量 $l = (l_1, \dots, l_m)$ 与温度 $T > 0$，令 $s_i = l_i / T$，$c = \max_j s_j$：
$$\operatorname{LogSumExp}(s) = c + \ln \sum_{j=1}^{m} \exp(s_j - c), \quad p_i = \exp(s_i - \operatorname{LogSumExp}(s))$$
在 $l_i \in [-500, +500]$ 极端值条件下，所有 $p_i$ 必须为有限值且 $|\sum_i p_i - 1.0| < 10^{-12}$。期望校准误差（ECE）按等宽分箱 $B_1, \dots, B_K$ 定义：
$$\operatorname{ECE} = \sum_{k=1}^{K} \frac{|B_k|}{N} \left|\operatorname{acc}(B_k) - \operatorname{conf}(B_k)\right|$$

### 2.3 半开 UTC 封道时间窗与粉雪时效衰减
评估时间 $t$ 落入封道窗的充要条件为：
$$t_{\text{start}} \le t < t_{\text{end}}$$
当 $t = t_{\text{end}}$ 时视为窗口已结束、雪道恢复开放。粉雪新鲜度衰减因子按半衰期 $H > 0$（小时）与耗时 $\Delta h = \max(0, (t - t_{\text{groom}})/3600)$ 计算：
$$f(\Delta h) = 2^{-\Delta h / H}, \quad \text{score}_{\text{fresh}} = \text{score}_{\text{fine}} \cdot \left(1 + \beta \cdot f(\Delta h) \cdot \min(1.0, \frac{\text{powder\_cm}}{30.0})\right)$$

### 2.4 批拼装不变性容差
对同一雪友请求 $r$ 与同一雪道集合，单请求推理（`batch=1`）与多请求混合拼批推理（`batch=N`，含不同候选长度 padding 掩码）所得每条雪道重排分差值满足：
$$\max_i \left|s_i^{(1)} - s_i^{(N)}\right| < 10^{-6}$$

### 2.5 最大余额法（Hamilton）配额守恒
给定目标总槽位数 $S$ 与各桶目标权重 $w_b \ge 0$（$\sum w_b > 0$）：
1. 计算精确配额 $q_b = S \cdot w_b / \sum_k w_k$；
2. 初始整数分配 $a_b = \lfloor q_b \rfloor$，余数 $r_b = q_b - a_b$；
3. 剩余槽位 $R = S - \sum_b a_b$ 按 $(r_b \text{ 降序}, w_b \text{ 降序}, b \text{ 字典序升序})$ 依次加 $1$。
满足严格守恒 $\sum_b a_b = S$。

### 2.6 固定雪道目录的流式积雪校准
校准只接受目录内 `slope_id`；目录外观测被拒绝并记录 `CALIB_UNKNOWN_SLOPE_IGNORED`，绝不创建目录外条目。目录摘要 `catalog_digest` 与每次校准依据摘要 `basis_digest` 均按第 3 节规范 JSON 哈希计算。

**量纲不变性**：每条观测在进入累加器前按精确换算因子转换到规范单位（粉雪厚度 cm、基站海拔 m、排队时长 min；支持 mm/m/in、km/ft、s/h 等别名）。换算先于任何统计运算，因此同一批观测换量纲送达不改变任何统计量。

**顺序与分批不变性**：每个（雪道 × 指标）格子维护一个增量/减量 Welford 累加器。在途批次内重复读数按 last-write-wins 先做反向更新；同一值集合无论乱序、拆批或补齐后送达，格子统计与 `basis_digest` 完全一致。撤回事件对在途批次用保留原值精确反向；对已关闭批次（保留值已释放以约束内存）使用撤回事件携带的原始读数执行减量 Welford：
$$\mu_{n-1} = \mu_n - \frac{x - \mu_n}{n-1}, \quad M_{2,n-1} = M_{2,n} - (x - \mu_n)(x - \mu_{n-1})$$

**内存边界**：折叠状态规模为 $O(|\text{catalog}| \times |\text{metrics}|)$，与累计观测条数 $N$ 无关；在途批次值映射在批次关闭后立即释放。观测条数扩大 10 倍时，折叠状态峰值内存不超过原基线的 2 倍（回执 `peak_state_bytes` / `baseline_state_bytes` 计量）。

**缺口与跨区雪质**：迟到（`LATE_OBSERVATION_GAP`）、撤回（`OBSERVATION_RETRACTED`）与从未上报（`OBSERVATION_NEVER_REPORTED`）的格子登记为缺口，绝不补零。雪区雪质聚合只统计有有效观测的雪道，并同时给出 `slope_coverage` 与 `missing_slope_ids`；因此迟到或撤回造成的缺口在跨区比较中不可能被计为雪质下滑。

### 2.7 校准发布回执与评分依据绑定
校准依据通过现有策略发布入口（第 3 节乐观锁协议）写入载荷键 `snow_calibration`。发布回执 `CalibrationPublishReceipt` 与线上评分必须可双向核对：
- 回执携带 `policy_version`、`config_hash`、`basis_digest`、`catalog_digest`、批次清单、接受/撤回计数、缺口数与内存计量；
- 线上评分响应与 `/healthz` 暴露同一策略快照内的 `calibration_binding`；
- 复核函数重算策略哈希与依据摘要（依据摘要覆盖除 `basis_digest` 自身外的全部依据字段），全部一致才判定 `verified=true`；
- 并发换版携带过期版本号时返回 `STALE_POLICY_VERSION`，回滚后线上策略与回执必须对应同一 `config_hash`，否则核对失败。

## 3. 策略哈希与乐观锁协议

- `config_hash`：对策略载荷字典执行 `json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)` 后取 SHA-256 十六进制摘要（前 16 位短标识与完整 64 位摘要并存）。
- 乐观锁发布：SQLite 启用 `PRAGMA journal_mode=WAL` 与 `BEGIN IMMEDIATE` 写锁事务，校验 `current_version == expected_version` 后递增版本并写入快照表；若版本不匹配立即回滚并抛出 `StalePolicyVersionError`。

## 4. 标准诊断与原因码

| 原因码 | 所属模块 | 含义 |
|---|---|---|
| `SKILL_ALIAS_NORMALIZED` | `skier_ctx_prep` | 非标准滑行等级别名已映射至标准等级 |
| `WAIT_TOLERANCE_CLAMPED` | `skier_ctx_prep` | 缆车排队耐受度超出安全区间已截断 |
| `CONSTANT_FEATURE` | `slope_welford_norm` | 特征列方差为零，输出零值并跳过除法 |
| `OOD_OFF_SEASON` | `powder_fine_ranker` | 请求月份不在雪季有效月内，触发拒识 |
| `OOD_ELEVATION_ENVELOPE` | `powder_fine_ranker` | 期望海拔超出雪场运营高度范围，触发拒识 |
| `OOD_PITCH_ENVELOPE` | `powder_fine_ranker` | 期望坡度超出雪场安全坡度范围，触发拒识 |
| `CLOSURE_HARD_DROPPED` | `groom_window_rerank` | 命中半开封道窗 `hard_close`，已裁剪 |
| `CLOSURE_SOFT_DEMOTED` | `groom_window_rerank` | 命中半开封道窗 `soft_demote`，已降权 |
| `MALFORMED_CLOSURE_WINDOW` | `groom_window_rerank` | 封道窗时间反转或缺失时区，已忽略并审计记录 |
| `ZONE_STREAK_BROKEN` | `zone_diversity_mix` | 滑动窗口触发雪区防连屏替换 |
| `STALE_POLICY_VERSION` | `slope_policy_vault` | 策略写入版本号过旧，乐观锁拒绝 |
| `STORAGE_READONLY_FALLBACK` | `core/resort_wal_store` | 目标路径不可写，自动降级至临时目录 |
| `CALIB_UNKNOWN_SLOPE_IGNORED` | `snow_calibration` | 观测雪道不在固定目录内，已拒绝并审计 |
| `CALIB_DUPLICATE_LAST_WRITE_WINS` | `snow_calibration` | 在途批次内重复读数，旧值反向移除后取最新值 |
| `LATE_OBSERVATION_GAP` | `snow_calibration` | 批次关闭后迟到读数被排除，格子按缺口处理而非补零 |
| `OBSERVATION_RETRACTED` | `snow_calibration` | 观测被撤回，贡献精确移除并登记缺口，跨区比较不计雪质下滑 |
| `OBSERVATION_NEVER_REPORTED` | `snow_calibration` | 目录格子在依据截止时仍无任何读数 |
| `CALIB_MALFORMED_VALUE_IGNORED` | `snow_calibration` | 非有限值、未知指标等畸形观测被拒绝 |
| `CALIB_UNKNOWN_UNIT_DEFAULTED` | `snow_calibration` | 未识别量纲按规范单位处理并审计 |
