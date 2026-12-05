# 契约规范与算法设计 (`camp_site_rank`)

## 1. 数据流与模块依赖拓扑（DAG）

```text
core.camp_wal_store (SQLite WAL + 原子 JSON 导出)
  ├── M1 campsite_attr_pack      (特征清洗、掩码拼批不变性)
  ├── M5 pitch_vacancy_guard     (WAL 乐观锁余量/预警版本 + 规则冲突硬裁决)
  ├── M2 trip_score_calibrator   (依赖 M1.contracts：稳定 Softmax、温度校准、拒识)
  ├── M3 rain_hazard_decay       (依赖 M1.contracts, M5.contracts：降雨阵风半衰期衰减 + 临期余位加权)
  ├── M4 terrain_diversity_opt   (依赖 M1/M2/M3/M5.contracts：多路异构分校准 + 地貌滑动窗打散)
  ├── M6 weekend_exposure_cap    (依赖 M4/M5.contracts：热门频控 + 最大余额法地貌配额守恒)
  └── M7 camp_decision_journal   (依赖 M6/M5.contracts, core：7 项不变量核验 + WAL 落盘 + 原子导出)
```

跨模块导入严格限制在 `__init__.py`、`contracts.py` 与 `service.py`，禁止跨子包直接导入内部算法实现文件。

## 2. 核心配置契约 (`configs/campsite_rank_policy.json`)

| 配置节点 | 关键字段 | 含义 |
| :--- | :--- | :--- |
| `feature_packing` | `altitude_norm_min_m`, `altitude_norm_max_m`, `max_tag_vocab`, `default_altitude_m` | 海拔归一化边界、有效设施标签词表与缺测回退值 |
| `calibration` | `temperature`, `abstain_prob_threshold`, `max_normalized_entropy`, `feature_weights`, `bias` | 温度缩放参数、拒识置信度下限、归一化熵上限与线性权重 |
| `weather_decay` | `rain_half_life_hours`, `wind_half_life_hours`, `severe_rain_mm_per_hr`, `severe_wind_mps`, `near_term_horizon_hours`, `near_term_urgency_boost_cap`, `near_term_boost_wind_gate_coefficient`, `near_term_boost_gate_floor`, `near_term_boost_yellow_alert_cap_ratio`, `near_term_boost_wind_overflow_cap_ratio` | 入住时段降雨/阵风半衰期、强降水与阵风参考阈值、48 小时临期窗口、稀缺加权上限及临界预报风门下限/黄警与大风超限封顶比例 |
| `terrain_diversity` | `supported_terrains`, `window_size`, `min_distinct_per_window`, `max_consecutive_same_terrain`, `mmr_novelty_weight`, `channel_weights` | 支持地貌集合、滑动窗长度、窗内最少地貌数、连出上限与多路融合权重 |
| `exposure_quota` | `default_page_slots`, `weekend_site_impression_cap`, `soft_throttle_ratio`, `terrain_target_shares` | 终排目标槽位、热门营地周末曝光硬上限、软限流阈值与地貌目标占比 |
| `hazard_rules` | `priority_order`, `red_alert_rain_mm`, `red_alert_wind_mps` | 多规则裁决优先序与气象自动红警触发阈值 |

## 3. 关键数学与算法规范

### 3.1 掩码归约与混长拼批不变性（M1）

对批内最大标签长度 $L_{\max}$ 与最大预报时步 $H_{\max}$，每个候选营地构造显式布尔掩码 $m_i \in \{0, 1\}^{L_{\max}}$，设施均值与干燥度归约定义为：

$$\bar{x}_i = \frac{\sum_{t=1}^{L_{\max}} m_{i,t} x_{i,t}}{\sum_{t=1}^{L_{\max}} m_{i,t}}$$

当分母为 0 时直接返回确定性回退值（`0.0` 或默认干燥度 `0.72`），保证补零位对单条特征与 L2 范数贡献恒为 0。

### 3.2 数值稳定 Softmax 与温度校准拒识（M2）

给定温度 $T > 0$ 与原始 Logits $z = (z_1, \dots, z_K)$，令 $s_k = z_k / T$、$s_{\max} = \max_k s_k$：

$$p_k(T) = \frac{\exp(\max(-700, s_k - s_{\max}))}{\sum_{j=1}^K \exp(\max(-700, s_j - s_{\max}))}$$

归一化香农熵为 $H_{\text{norm}} = -\frac{1}{\ln K}\sum_{k=1}^K p_k \ln p_k \in [0, 1]$。当预订概率低于 `abstain_prob_threshold`、归一化熵高于 `max_normalized_entropy` 或低意图概率占主导时，输出 `decision = "ABSTAIN"`。

### 3.3 入住时段降雨/阵风半衰期衰减与门控临期余位加权（M3）

**风险窗口对齐实际入住时段。** 预报时步 $k$ 表示距当前第 $k$ 小时；风险只统计 $k \ge \Delta h$（入住时刻，含临界时步）的入住时段序列，半衰期偏移在入住时刻重新归零：第 $j$ 个入住时段时步的权重为 $w(j)=\exp(-\ln 2\cdot j/h_{1/2})$。因此入住前已停的暴雨/阵风不再压低营地，雨过天晴营地与全晴营地风险一致。当预报在入住前结束（无 $k \ge \Delta h$ 时步）时，保守地将最临近入住的最后一个预报时步作为单步入住代理，而非假定风险消失。

对入住时段每小时雨量 $r_j$，先归一化 $u_j = \min(1, r_j / R_{\text{severe}})$ 再施加凸性惩罚 $0.6 u_j + 0.4 u_j^{1.65}$，按半衰期权重求均值得到降雨风险；阵风以 $4.5\text{m/s}$ 静风阈值与严重风跨度归一后采用 $0.5n+0.5n^{1.5}$ 凸性曲线，同样在入住时段内加权聚合。

**临期余位提权（$\Delta h \le 48$、未硬拦截、$v \ge 1$）采用三门控，临界预报保守压降但保留部分提权：**

$$B_{\text{raw}} = B_{\max}\cdot \underbrace{\exp\!\left(-\frac{\Delta h}{0.55\cdot 48}\right)}_{\text{时间紧迫度}}\cdot S(v)\cdot g_{\text{rain}}\cdot g_{\text{wind}}$$

- 降雨连续门 $g_{\text{rain}}=\max(0,\,1-1.45P_{\text{rain}})$；
- 阵风连续门 $g_{\text{wind}}=\max(\phi,\,1-\kappa P_{\text{wind}})$，下限 $\phi=0.10$ 保证临界风况下仍保留部分提权；
- 硬封顶比例 $\rho$ 独立于连续门生效，封顶一旦触发即以 $\rho$ 替换连续门（下限不得抬升封顶）：黄色预警 $\rho \le \rho_{\text{yellow}}=0.45$；入住时段峰值阵风 $\ge R_{\text{wind}}$ 时 $\rho \le \rho_{\text{wind}}=0.50$；两者同时命中取更小值。即**大风超限或黄色预警营地不得靠临期余位拿满提权，但保留保守部分提权**；
- ORANGE / RED / SOLDOUT 与硬拦截营地提权直接为 $0$。

最终 $B=B_{\text{raw}}$（无封顶）或 $B=B_{\max}\cdot\text{紧迫度}\cdot S(v)\cdot\rho$（触发封顶），并输出 `boost_weather_gate` 与 `boost_cap_ratio` 审计字段。

### 3.4 多路异构分值校准与地貌滑动窗重排（M4）

对每个召回通道 $c$ 的请求内样本序列 $\{x_{c,i}\}$，计算均值 $\mu_c$ 与标准差 $\sigma_c$；若 $\sigma_c < 10^{-9}$ 则置为 $0.5$，否则映射为 $\tilde{x}_{c,i} = \sigma((x_{c,i} - \mu_c) / \sigma_c)$ 后再按归一化通道权重线性融合。随后以贪心滑动窗策略构造终排候选序：优先满足 `max_consecutive_same_terrain <= 1` 与窗口内至少 `min_distinct_per_window` 类地貌，结合新颖度奖励提升未出现地貌排序。

### 3.5 WAL 乐观锁与多规则冲突硬裁决（M5）

- 规则优先级固定为 `HARD_CLOSURE > HAZARD_RESTRICT > INVENTORY_EXHAUSTED > SOFT_ADVISORY > PROMO_BOOST`。一旦命中前三类阻断规则，立即将 `hard_blocked = True` 并将 `promo_delta` 清零。
- 状态更新采用 SQLite WAL `BEGIN IMMEDIATE` 事务内 `WHERE site_id = ? AND version = ?` 条件更新，行计数不为 1 时回滚并抛出 `VersionConflictError`。

### 3.6 最大余额法地貌配额守恒（M6）

对有效可用地貌集合执行容量上限水填（Water-filling）与最大余额法（Hamilton Apportionment）：任何地貌当理论配额达到可用候选上限时先锁定上限并将剩余槽位重分配给其余地貌，其余地貌先取下整，再按小数余额降序、目标占比降序、地貌名字典序依次补齐余数槽位，确保 $\sum_g q_g = \min(N_{\text{req}}, \sum_g A_g)$ 严格成立。

## 4. SQLite WAL 表结构

- `global_edition(edition_key PRIMARY KEY, edition_num INTEGER, updated_at TEXT)`
- `pitch_inventory_state(site_id PRIMARY KEY, terrain TEXT, total_pitches INTEGER, vacant_pitches INTEGER, alert_level TEXT, alert_reason TEXT, active_rules_json TEXT, version INTEGER, updated_at TEXT)`
- `camp_decision_journal(journal_id PRIMARY KEY, request_id TEXT, state_edition INTEGER, selected_count INTEGER, blocked_count INTEGER, abstained_count INTEGER, invariants_passed INTEGER, payload_json TEXT, created_at TEXT)`

## 5. HTTP API 契约

- 所有请求与响应均使用 `application/json; charset=utf-8`。
- `POST /api/v1/vacancy-guard/update` 在 `expected_version` 过期时返回 `409 Conflict` 与 `{"error": "version_conflict", "site_id": ..., "expected_version": ..., "actual_version": ...}`。
- `POST /api/v1/rain-decay/preview` 接受可选 `alert_level`，返回入住时段雨/风风险、`boost_weather_gate`、`boost_cap_ratio`、`stay_window_peak_wind_mps` 与 `wind_overflow_limit`。
- `POST /api/v1/rank` 返回完整的 `pack_summary`、`calibration`、`weather_decay`、`terrain_diversity`、`exposure_plan` 与 `decision_journal` 字段。当 M7 任一不变量核验失败时返回 `422 Unprocessable Entity` 与 `{"error": "decision_invariant_failed", "state_edition": ..., "failed_checks": [...]}`；失败决策不写 WAL 台账、不导出 JSON，上一成功版本及其审计证据保持不变（失败保留旧版）。
- 同一排序入口（同 `request_id`）在警戒更新后重跑：终排、审计台账与原子导出均按最新 `state_edition` 重新生成；`journal_id` 与导出文件名带版本与随机后缀，旧台账/旧文件仅追加不覆盖。
