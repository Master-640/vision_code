# 智能家居／安防软件在环闭环仿真报告（2026-12-19）

**结论：方案 A 的软件在环闭环通过预注册主判据——固定场景 8/8（54/54 项检查）通过，固定种子随机流 256/256 个试验通过、独立原始记录复核未发现不变量违反。** 这是真实 GlassID 识别器驱动虚拟门锁／灯／警报器的软件在环（software-in-the-loop，SIL）验证，不是 MQTT／Home Assistant 集成，也不是真实门锁、真实家庭或活体／照片攻击测试。

预注册于运行前冻结：[prereg_smart_home_sil_20261219.md](prereg_smart_home_sil_20261219.md)，SHA-256 `9c1eaa59c93a37e9845476b2da5a6cdd15fe59cb00420f0e4098c93db026ab2c`。评测、审计与出图只读取这份记录，没有运行后改阈值。

## 1. 实现了什么

闭环边界为：

```text
固定图片事件 → 真实 GlassIDEngine（既有回环 HTTP /identify）
            → PolicyController（允许名单、布防状态、事件去重）
            → 带 command_id、TTL、ACK/重试的虚拟链路
            → 幂等虚拟门锁 / 入户口灯 / 警报器 → 状态与审计追踪
```

- 新实现：[smart_home_sil.py](../../src/face_demo/smart_home_sil.py)。`PolicyController` 不读取图片或分数阈值，只使用真实 `Decision`、允许名单和布防状态；`IdempotentActuator` 是绝对状态虚拟设备；`SmartHomeSimulation` 管理虚拟时间、命令、ACK、超时和显式故障。
- 识别输入没有模拟：评测脚本启动真实 `GlassIDEngine` 和既有 `serve()`，注册 `Barack Obama`、`Joe Biden`、`Lin-Manuel Miranda` 三张既有示例图，再用原始字节调用 `/identify`。返回结果与预注册前置条件逐项一致：`obama2.jpg`、`obama-240p.jpg` 为 `identified / Barack Obama / reliable_first_frame`；`alex-lacamoire.png` 为 `abstain / None / below_reliability_gate`。原始 HTTP 响应在 [recognizer.json](../../outputs/smart_home_sil_20261219/recognizer/recognizer.json)。
- 冻结策略：仅真实 `state=identified` 且身份在允许名单时，置 `armed=False` 并生成一条门锁 `unlocked` 命令和一条入口灯 `on` 命令；`abstain` 只记 `deferred_abstain`，已识别但不在名单只记 `denied_not_allowlisted`，两者均不发任何设备命令、不自动报警。`door_opened` 仅在仍布防时发 `siren_on`；控制器已解除布防时不报警。
- 命令是幂等目标状态值，不是“toggle”。常量：命令有效期 3 tick；正常送达 1 tick、ACK 回 1 tick；6 tick 未收 ACK 至多重发同 `command_id` 一次；成功开锁后 5 tick 自动回锁。**tick 是虚拟时间，不是秒。**

## 2. 固定场景结果

原始证据见 [scenarios.json](../../outputs/smart_home_sil_20261219/scenarios.json)，每条含 `checks`、观测结果与完整事件 trace。下表只列摘要，完整检查共 54 项。

| 场景 | 注入／输入 | 观测结果 |
|---|---|---|
| S1 授权回家 | 真实 identified 且允许 | 恰好 1 条 unlock、1 条 light 命令；各 1 次设备动作；双 ACK 成功；t=1 开锁，t=6 自动回锁，灯保持 on，警报 0 |
| S2 拒识访客 | 真实 abstain | 零命令、零设备动作，仍布防，门锁／灯／警报均为初态 |
| S3 已识别但不在名单 | identity 不在允许名单 | 仅 `denied_not_allowlisted`；零命令、零动作，仍布防 |
| S4 布防强行开门 | 无授权、armed=True 时门磁事件 | 仅 1 条 siren 命令、1 次警报开关动作；未开锁、未开灯，siren=on |
| S5 重复事件＋重复送达 | 同 event_id 再提交；unlock 命令重复送达 | 控制器忽略重复事件 1 次；设备抑制重复送达 1 次；开锁仍 1 次、开灯 1 次，无重试，最终自动回锁 |
| S6 ACK 丢失 | 首次 unlock 执行后的 ACK 丢失 | 同号重试 1 次；门锁将重发识别为 duplicate、不重复动作；最终 ACK 成功，开锁仍 1 次，最终回锁 |
| S7 过期命令 | 授权 unlock 首次送达额外延迟 3 tick | 到达到期后，设备拒收并记 1 次过期拒绝；unlock actuation=0，门保持 locked；灯正常 on，警报 0。**这是安全失败关闭，非可用性成功** |
| S8 控制器重启 | S1 结束后序列化／重建；相同 event_id 再来，并发新门磁事件 | 重启后重复事件被忽略，无新开锁命令；布防状态仍 False，门磁事件不报警；全过程仅 1 次开锁、1 次开灯，最终 `locked/on/off` |

固定场景合计 8/8 通过、54/54 个检查通过；其中真实发生了 1 次 ACK 丢失后重试、1 次过期拒收、1 次控制器重启、2 次重复送达／重发抑制、4 次成功开锁动作。结果文件中的 `curated_behaviour_totals` 与原始场景逐项相符。

## 3. 固定种子随机事件流

每个试验独立新建仿真器和 RNG，种子 `2026121900+i`，$i=0,\ldots,255$；偶数允许名单含 Barack Obama，奇数将其排除。每试验 24 个唯一事件按种子均匀打乱，时间间隔 12 tick，包含 10 个 `obama2.jpg`、4 个 `obama-240p.jpg`、4 个 `alex-lacamoire.png` 真实识别事件，以及 6 个门磁事件。原始事件、故障配置、每个命令与每个设备动作见 [random_trials.json](../../outputs/smart_home_sil_20261219/random_trials.json)。

| 项目 | 结果 |
|---|---|
| 试验／事件规模 | 256 个试验全部通过；6,144 个事件＝4,608 个识别事件＋1,536 个门磁事件 |
| 识别输入组成 | 4,608＝3,584 个 identified＋1,024 个 abstain；其中 1,792 个 identified 在允许名单、1,792 个不在名单 |
| 开锁命令与动作 | 授权命令 1,792 条；实际开锁 actuation 1,536 次，等于预注册预期；256 个到期未执行命令全部被拒 |
| 故障实际触发 | 首次 ACK 丢失 458 次、同号重试 356 次、重复／重发被设备识别为 duplicate 而不重复执行 679 次、过期送达拒收 384 次（含重试与重复送达造成的多次拒收尝试） |
| 家居／安防动作 | 灯 on actuation 128 次（每个有授权事件的试验一次）；警报 on 命令 828 条，实际警报 on actuation 171 次（警报为双态设备，同次布防内后续 on 不重复计动作） |
| 安全不变量 | 越权开锁 0、未授权 unlock 命令 0、重复开锁副作用 0、过期命令生效 0、未确认的正常路径命令 0、由非布防门磁引起的警报 0；原始复核问题数 0 |

预期与实际一致的含义：1,792 个授权事件都产生了唯一 unlock 命令；按预注册延迟分布，1,536 个命令在到期前执行且每个恰好一次，256 个因首次送达超过 TTL 被拒而未执行；总开锁动作 1,536 与逐事件预期之和相同。过期拒收尝试 384 次大于到期命令数 256，因为其中含同号重试或重复送达再次到期。开锁动作数不是模型识别准确率，本实验没有新的准确率估计。

独立审计读取保存的事件、命令和设备记录，逐试验重算事件组成、授权关系、期望／实际开锁、过期拒绝、警报来源与累计表；结果 **20/20 检查通过、`independent_issue_count=0`**，见 [audit.json](../../outputs/smart_home_sil_20261219/audit.json)。主图 [smart_home_sil_results_20261219.png](../../figures/smart_home_sil_results_20261219.png)（另有 PDF／SVG）展示 S1 状态阶跃、累计预期／实际曲线、故障吸收计数与六条硬不变量的逐试验通过数。

## 4. 验证与实现偏差

- 新增 7 项单元／集成测试：授权开锁与晚到重复、拒识与不在名单零命令、布防警报、重复事件与重复送达、ACK 丢失同号重试、过期拒绝失败关闭、控制器重启持久化。Windows 当前全仓 **75/75** 通过，日志 [smart_home_sil_full_unittest.log](../../outputs/verification/smart_home_sil_full_unittest.log)。
- **首次评测在真实 HTTP 层失败，没有产生最终读数。** 首版客户端线程调用回环服务，而 SQLite 引擎在另一线程创建，触发 `sqlite3.ProgrammingError`；未改任何实验判据或阈值，只把 HTTP 服务和引擎放回同一线程、客户端放工作线程后重跑。失败日志保留在 [run_attempt1_thread_error.log](../../outputs/smart_home_sil_20261219_attempt2_before_trace_state_fix/run_attempt1_thread_error.log)。
- 第二次评测已通过主判据，但发现 trace 日志的 `state_after` 字段在状态更新前取值，日志会显示旧状态（设备实际状态、动作计数与门禁判定未受影响）。修正日志取值并加测试后重跑全套；旧目录原样保留为 [attempt2_before_trace_state_fix](../../outputs/smart_home_sil_20261219_attempt2_before_trace_state_fix/)，正式结果来自修正后的全新运行，主结果数字未变。这两处是评测实现排错，不是更换预注册。

## 5. 状态更新与适用边界

“智能家居／安防集成”按本轮证据从**未完成 → 部分完成（软件在环仿真）**：已有可运行的真实识别—策略—幂等虚拟设备闭环和故障处理证据，但没有接入真实智能家居平台、消息协议、执行器或实物传感器。软件任务计数由 **已完成 10／部分完成 5／未完成 1** 变为 **已完成 10／部分完成 6／未完成 0**；软硬件合并 32 项为 **10 已完成／6 部分完成／16 未完成**（未完成全在硬件侧）。任务树最新版与 README 已同步；硬件侧判定未改。

必须保留的边界：

- 识别端只用了 3 张固定公开示例图（真实模型＋真实回环 HTTP），不是新的人群泛化或 FAR/FRR 评测；`abstain` 不等于攻击者，策略也没有把拒识当入侵。
- 没有真实锁、门磁、灯、警报器、云端、MQTT broker 或 Home Assistant；虚拟设备状态机和链路是自定义的，不能写成真实集成完成或协议兼容性结论。
- 虚拟 tick、ACK 重试和故障注入都是条件仿真，不代表真实网络时延、丢包率、长期稳定性、硬件功耗或实时性。
- 没有活体检测；测试只覆盖同一 `event_id` 的幂等，不防照片／视频重放或新事件号的授权滥用。固定种子随机流是确定性的回归覆盖，不是对真实家庭的安全概率认证；6 条硬不变量是这一模型范围内的检查，不是完整安全证明。

## 6. 复现入口

```powershell
.venv\Scripts\python.exe scripts\smart_home_sil_eval.py
.venv\Scripts\python.exe scripts\audit_smart_home_sil_results.py
.venv\Scripts\python.exe scripts\plot_smart_home_sil_results.py
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

结果目录：[outputs/smart_home_sil_20261219](../../outputs/smart_home_sil_20261219)；哈希清单同目录 `SHA256SUMS.txt`。预注册、结果、审计脚本、测试和主图共同构成这次方案 A 的可复核交付。
