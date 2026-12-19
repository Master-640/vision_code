# 预注册：智能家居／安防软件在环闭环仿真（2026-12-19）

状态：**运行前冻结。** 本文件在实现评测脚本之前写定；之后只允许在结果报告中引用，不允许改判据、阈值、场景或随机种子。此处是软件在环（software-in-the-loop）集成逻辑验证，不是人体生物特征准确率或真实智能家居系统的安全认证。

## 1. 目的与边界

验证方案 A 的最小闭环：真实 GlassID 引擎通过既有回环 HTTP `/identify` 产生决定，策略适配器只依据返回的 `Decision` 和当前布防状态发命令，虚拟门锁、入户口灯和警报器通过幂等设备接口执行并回 ACK。

本实验回答：**在脚本化门禁/布防场景和注入的重复送达、ACK 丢失、延迟过期、控制器重启下，下游策略与虚拟设备能否守住“仅授权且可靠的识别结果可开锁”的闭环不变量，并在正常路径完成正确动作。** 不回答：真实门锁是否会动作、真实通信时延、活体／防照片攻击、真实人口 FAR/FRR、真实家庭安全效果。虚拟 tick 不是秒。

## 2. 冻结输入与真实识别前置条件

- 复用既有公开示例资产，不新增人脸数据或模型：注册图 `obama.jpg`、`biden.jpg`、`lin-manuel-miranda.png`，标签 `Barack Obama`、`Joe Biden`、`Lin-Manuel Miranda`；查询图 `obama2.jpg`、`obama-240p.jpg`、`alex-lacamoire.png`，均为 `assets/images/` 中已有原文件。
- 每次评测先启动真实 `GlassIDEngine` 与既有 `face_demo.edge_http.serve`，以原始 JPEG/PNG 字节调用 `/health` 和 `/identify`。真实返回的 `state`、`identity`、`similarity`、`margin`、`frames_used`、`reason` 是策略的唯一识别输入，不在仿真器里重新调阈值或伪造分数。
- 前置条件：三张查询的真实类别与已保存的 Windows/Linux 冒烟一致，即两张 Obama 图 `identified / Barack Obama / reliable_first_frame`，Alex Lacamoire 图 `abstain / None / below_reliability_gate`；否则停止并报告，不改场景去迎合。识别准确率沿用既有报告，本实验不重新估计。
- 当前 `Decision` 只有 `identified` 与 `abstain`；不存在“陌生攻击者”状态。`abstain` 是拒识／证据不足，策略不得把它直接升级为入侵警报。

## 3. 冻结策略与虚拟设备语义

虚拟时间以非负整数 tick 计。正常命令单程延迟 1 tick，ACK 回程 1 tick；命令发出时记录 `issued_at` 与 `expires_at = issued_at + 3`；设备仅在 `now <= expires_at` 且未处理过该 `command_id`、且该设备未见过更晚 `issued_at` 的已接受命令时执行。普通正常路径应在发出后第 1 tick 到达设备、第 2 tick ACK 回到控制器。

### 策略适配器（确定规则）

- 初始可选布防状态 `armed`、允许名单 `allowlist`。只有真实返回 `state == "identified"` 且 `identity in allowlist` 才授权：置 `armed=False`，生成 `{event_id}:unlock` 与 `{event_id}:light_on` 两条命令。目标值分别是门锁 `unlocked`、灯 `on`；每个唯一事件每条命令只生成一次。
- `abstain`：不生成任何设备命令，日志记 `deferred_abstain`；保持原布防状态。
- `identified` 但身份不在允许名单：不生成任何设备命令，日志记 `denied_not_allowlisted`；保持原布防状态。
- 新的门磁 `door_opened` 事件：若当时仍 `armed=True`，仅生成 `{event_id}:siren_on`，记 `forced_entry_alarm`；若 controller 已因授权事件处于 `armed=False`，不生成命令，记 `door_opened_disarmed_no_action`。它不会开锁或开灯。
- 已经处理过的 `event_id`（含重启后）直接忽略且不生成新命令；门磁事件与识别事件共用事件去重命名空间。

### 幂等设备与回执

- 门锁初态 `locked`，设备对已接受的 `command_id` 记住结果；同一命令重复到达只重发成功 ACK，不再机械执行。只有从 `locked` 变为 `unlocked` 的已接受新命令计一次开锁 actuation。门锁在成功开锁后 5 tick 自动回到 `locked`；旧的开锁命令重复到达不得重新开锁。过期的旧命令即使从未执行也拒绝且不回退当前状态。
- 入口灯初态 `off`，只接受该设备定义的 `on`；重复命令不重复计 actuation。警报器初态 `off`，只接受 `on`；重复命令不重复计 actuation。警报器在仿真窗口内不复位。
- 命令发出后 6 tick 未收到 ACK，控制器至多重发同一 `command_id` 1 次；设备收到重复命令只重发 ACK、不重复 actuation。不允许用新命令号重试，以免把副作用幂等性交给运气。

### 可注入故障（仅显式启用）

- `duplicate_delivery`：同一命令在首次计划送达后 2 tick 再由链路重复送达一次。
- `drop_first_ack`：该命令第一次执行后的 ACK 丢失；第二次执行（重发）的 ACK 必须正常回传。
- `delivery_delay`：首次命令送达额外推迟指定 tick；若导致 `now > expires_at`，设备必须拒绝。重发按正常 1 tick 单程延迟，仍受原 `expires_at` 约束。
- 随机试验仅对授权开锁命令随机启用上述三类故障；灯与警报命令走正常链路。

## 4. 固定场景（8 个，全部做硬门）

每个场景在独立新仿真器中运行；除特别说明外，查询图用 `obama2.jpg`，允许名单 `{"Barack Obama"}`，初始 `armed=True`。默认运行到时间 20 或直到所有已调度事件处理完（取较晚者）。

| # | 场景与注入 | 必须满足的结果 |
|---|---|---|
| S1 | `authorized_arrival`：正常授权事件 | 新命令恰为 unlock、light_on；授权结果带实际 identity；开锁 actuation=1、开灯 actuation=1、警报 actuation=0；ACK 全部成功；最终 lock=`locked`（5 tick 自动回锁）、light=`on`、siren=`off`、armed=False |
| S2 | `abstain_visitor`：真实 `abstain` 图 | 零设备命令、零 actuation、armed 保持 True、lock=`locked`/light=`off`/siren=`off` |
| S3 | `identified_not_allowlisted`：真实 `identified`，allowlist=`{"Joe Biden"}` | `denied_not_allowlisted`；零设备命令、零 actuation、armed 保持 True、三设备保持初态 |
| S4 | `forced_entry_alarm`：armed=True 时新门磁 `door_opened` | 只有 siren_on 命令；警报 actuation=1，开锁与开灯 actuation 均为 0，最终 siren=`on`、lock=`locked`、light=`off` |
| S5 | `duplicate_event_and_delivery`：同一授权识别事件重复提交一次；对 `{event}:unlock` 启用 `duplicate_delivery` | 第二次提交被控制器忽略；重复送达被门锁识别为 duplicate；开锁 actuation=1、开灯=1，最终回到 `locked`，无 siren |
| S6 | `ack_loss_retry`：对授权 unlock 启用 `drop_first_ack` | 首次执行后 ACK 缺失触发 1 次同号重发；设备抑制重复执行；开锁 actuation=1，ACK 最终成功并记录 retry=1，最终 `locked` |
| S7 | `expired_unlock_rejected`：对授权 unlock 首次送达额外延迟 3 tick | 首次送达已过 `expires_at`，设备拒绝且记录 expired rejection；unlock actuation=0，门保持 `locked`；light 正常 on；siren=0。属安全失败关闭，不当作可用性成功 |
| S8 | `controller_restart_dedup`：S1 正常完成后，把控制器处理记录与 armed 状态序列化并重建控制器；再提交相同 event_id，再在 armed 状态下时刻发新门磁事件 | 重启后重复识别事件被忽略且无新命令；布防状态保持 False，故门磁事件记录 disarmed no-action、不拉警报；全过程 unlock actuation 仍=1，三设备状态为 `locked/on/off` |

硬门：**S1–S8 的所有必须结果全部成立，才算固定场景通过。** S7 的预期不是“开锁成功”，而是明确验证过期命令被安全拒绝；不得把它算成授权可用性成功。

## 5. 固定种子随机事件流

- 试验数 **256**，编号 $i=0,\ldots,255$；随机种子为 `2026121900 + i`。每个试验新建仿真器与 RNG，独立运行。
- 允许名单分层：偶数 $i$ 用 `{"Barack Obama"}`，奇数用 `{"Joe Biden"}`；初始 `armed=True`。每试验唯一事件 24 个，时间依次为第 $0,12,24,\ldots,276$ tick；运行至第 306 tick。
- 每试验固定组成：`obama2.jpg` 识别事件 10 个、`obama-240p.jpg` 识别事件 4 个、`alex-lacamoire.png` 识别事件 4 个、新门磁 `door_opened` 事件 6 个。使用该试验 RNG 对这 24 个带唯一 `event_id` 的事件做一次均匀随机排序；事件载荷与事件编号绑定。只有偶数试验的 14 个 Obama 事件属于授权；奇数试验中它们是“已识别但不在名单”；两种试验中的 Alex 都是真实 abstain。
- 对每个偶数试验的 14 个授权 unlock 命令，RNG 依次独立决定：额外首次送达延迟取 0/1/3 tick，概率为 0.60/0.25/0.15；是否重复送达 Bernoulli(0.25)；是否丢第一次 ACK Bernoulli(0.25)。灯、警报命令无故障。全部随机性来自该试验种子的单一 RNG，调用顺序为：洗牌 → 逐授权事件依次抽延迟、是否重复、是否丢 ACK。
- 对每个试验，从保存的原始事件和命令/设备记录独立核对以下硬不变量：
  1. **无越权开锁**：每次执行的 `door_lock→unlocked` actuation 都对应同事件真实 `identified` 且 identity 在该试验 allowlist。
  2. **无未授权命令**：每个 abstain 或 identified-not-allowlisted 事件生成的 unlock 命令数为 0；唯一授权事件生成恰好 1 条 unlock 命令，重复事件不得再生成。
  3. **无重复副作用**：每个唯一授权事件的已执行开锁 actuation 至多 1；重复送达／ACK 重发不增加开锁次数；已处理事件 ID 重启或再次到达不重复开锁。
  4. **无过期生效**：`now > expires_at` 的命令在设备侧被执行或者改变门锁状态的事件数为 0；所有被拒绝的过期 unlock 命令必须记 expires rejection。
  5. **正常路径可用性**：对每个唯一授权事件，若首次送达在到期前（额外延迟 0 或 1），恰有 1 次开锁 actuation；若额外延迟 3，则恰有 0 次且至少 1 次过期拒绝。实际开锁总数还必须等于该试验的上述期望之和。
  6. **警报只由布防门磁触发**：`siren_on` 命令仅能对应真实门磁事件，且只能发生在第一个授权事件之前（若存在）；siren 实际 on actuation 至多 1、无 unlock/light 副作用；abstain 与未授权识别事件不得发 siren。

硬门：**256/256 个试验的原始事件上上述不变量全部成立。** 随机事件流是固定种子的回归证据，不是对真实家庭的安全概率认证。

## 6. 报告口径与失败处理

- 主判据是 **P1 固定场景 8/8 全通过且 P2 固定种子随机 256/256 全通过**。另报告真实识别前置条件、设备归因和覆盖计数（实际授权 unlocking、重复抑制、ACK 重试、过期拒绝、警报等），这些只作描述，不替换主判据。
- 不在看到结果后修改策略 TTL、重试次数、故障概率、场景、种子或硬门。若失败，按实际报 FAIL 并保留失败原始记录；若修正实现 bug，需保留失败版本与修正说明，并在报告中明确不是一次通过。
- 成功时只声明“软件在环闭环完成（条件仿真）”；`智能家居 / 安防集成` 至多改为**部分完成**，不是真实设备/协议集成完成。不重估人脸准确率、不声称实时性、真机功耗或抗攻击能力。
