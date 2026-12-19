# 报告三｜本机 TCP 双向认证与加密传输演示实测

**内部审阅稿 · 2026-12-17 · 仅本机回环软件演示**

**结论先行：** 在 Windows 本机用独立服务端进程与客户端、强制 TLS 1.3、双方校验证书，**30/30 次合法会话完成双向 READY→PING→PONG**；缺客户端证书、客户端证书由不受信 CA 签发、明文 TCP、密文翻转 1 bit 四类负例各 **5/5 被拒绝**。4 MiB 载荷双向回显一致，总有效载荷吞吐 **69.3 MiB/s**。这证明本机软件通道可行，不等于已完成眼镜到手机/云端的端到端接入。

## 1. 实现与信任边界

- **通道**：Python 3.12 标准库 `socket` + `ssl`，TCP 仅绑定 `127.0.0.1`。服务端与客户端各是一套 TLS 上下文，最低/最高版本均为 **TLS 1.3**，实际协商 **TLSv1.3 / TLS_AES_256_GCM_SHA384**。
- **双向认证**：服务端 `CERT_REQUIRED` 并加载本地演示 CA；客户端开启 `check_hostname` 与 `CERT_REQUIRED`，服务端证书 SAN 含 `localhost` 和 `127.0.0.1`，客户端以 `127.0.0.1` 连接并校验证书。服务端记录客户端证书 SHA-256，验证的是受信客户端证书。
- **应用层帧**：4 字节大端长度前缀 + 载荷；READY、PING、PONG、CLOSE 都经 TLS 加密通道传输。服务器只在完成 TLS 双向认证后发送 READY。
- **证书**：每次运行生成仅用于本机演示的临时 RSA-2048 CA、服务端/客户端叶证书和未受信测试 CA；有效期为 30 天，保存在 `outputs/tcp_mtls/pki/`，属于一次性测试凭据，**不得用于生产、不得当作真实设备凭据**。报告正文只记指纹与主体，不复制私钥到大创交付目录。

![图 1 本机 TLS 1.3 双向认证的正例、四类负例、握手时延与回显吞吐](../../outputs/tcp_mtls/mtls_results.png)

## 2. 实测结果

| 测试 | 尝试次数 | 达到预期 | 关键读数或拒绝证据 |
|---|---:|---:|---|
| 合法双向会话（完整握手→READY→PING→PONG） | 30 | 30/30 通过 | 握手时延均值 9.24 ms、P50 9.98 ms、P95 13.24 ms；往返均值 0.248 ms |
| 客户端不出示证书（其余配置合法） | 5 | 5/5 拒绝 | 服务端均未把该连接记为 handshake_ok |
| 客户端证书由未受信 CA 签发 | 5 | 5/5 拒绝 | 服务端握手拒绝；客户端没有收到 READY |
| 明文 TCP 发送探测文本 | 5 | 5/5 拒绝 | 服务端握手拒绝；无 TLS 加密通道、无 READY/PONG |
| 合法客户端的应用密文翻转 1 bit | 5 | 5/5 拒绝 | 中继确已改密文；客户端 `SSLError`，从未收到 READY；服务端 5 次均未收到合法 PING |

四类负例的原始客户端异常分别是：缺证书与不受信 CA 两类合计出现 `SSLError` 与 `EOFError`（由 TLS 1.3 服务端拒绝的时序决定），明文为 `ConnectionResetError`，密文篡改为 `SSLError`。**注意**：TLS 1.3 的客户端 `wrap_socket()` 可以在本地先返回“握手 API 成功”，实际证书拒绝随后在服务端告警/读取 READY 时暴露；因此本报告以“服务端未接受且没有收到 READY/PONG”作为拒绝判据，没有把客户端 API 返回当成认证成功。

- **服务端对账**：预期 51 条会话记录（30 合法＋1 回显＋20 负例），实际收到 **51** 条；状态为 **31 ok、15 handshake_rejected、5 exchange_error**。`31 ok` 正对应 30 次合法握手加 1 次回显会话；篡改的 5 次只到握手但未完成合法双向交换，因此记为 `exchange_error`，不是 `ok`。服务端未把任何缺证书、错 CA、明文或篡改会话记为成功双向交换。
- **篡改定位**：服务端禁用 TLS session ticket；本机 TCP 中继在客户端 Finished 之后、服务端发出首条应用数据 TLS 记录时命中外层 content type 23（Application Data）记录，长度 **79 B**，把记录最后 1 个密文字节 XOR 0x01。5/5 次均实际应用了篡改，且客户端全部报 `SSLError`、未收到 READY。该测试说明 AEAD/TLS 对传输中篡改的完整性保护生效。
- **有效载荷回显**：在另一条合法认证连接上发送 4,194,304 B（4 MiB）确定性随机载荷，服务端逐字节回显；往返共 8 MiB 应用载荷，耗时 0.1154309 s，回显相等，SHA-256 为 `8f8705bff07dcadf200f11116080cd2cae7b46c0f066a284e70ee6a2c881a41c`。双向合计 69.31 MiB/s；折算每方向 34.65 MiB/s。该值只算应用载荷，不含 TLS 记录、TCP 与长度前缀开销，也不代表真实无线链路。

## 3. 正确解读与限制

1. **这是本机回环的原型演示，不是端云部署。** 没有经过手机、眼镜、Wi‑Fi、NAT、跨主机时钟或丢包环境；网络性能和安全结论不能外推到真实部署。
2. **这是 TLS 双向证书认证，不是完整安全产品。** 未做证书吊销/轮换、密钥托管、权限隔离、重放窗口、速率限制、审计持久化、SQLCipher 或服务端身份管理的压力测试。演示 CA 和密钥是临时测试凭据。
3. **完成了什么：** 在原仓库没有网络通信代码的基础上，新增可复跑的本机 TCP＋TLS1.3 mTLS 客户端/服务端、READY/PING/PONG 与回显、四类负例和原始记录。可把它作为软件原型阶段的“双向认证通信”证据；若原任务要求真实眼镜—手机—云端链路，应将本项标为“本机软件演示完成、整机链路未完成”。
4. **没有改现有识别默认路径。** 该通道还没有接入日常 demo 的自动上传或数据库同步；它证明独立通信组件可用。

## 4. 证据与复现

- 聚合结果：`outputs/tcp_mtls/results.json`，字段 `valid_summary`、`echo`、`negative_summary`、`server_log_summary`、`judgement`。
- 原始逐次记录：`outputs/tcp_mtls/valid_sessions.csv`、`negative_attempts.csv`、`server_events.jsonl`；证书主体/指纹在 `certificates.json`（私钥仅在本地 `pki/`，不进归档）。
- 预先固定的协议：`docs/02_软件与算法/prereg_emergency_20261217.md`（第三节）。
- 复现命令（在仓库 `D:/code_in_vscode/vision_code`，换新目录避免覆盖）：`.venv/Scripts/python.exe -X utf8 src/scripts/mtls_experiment.py run --out-dir outputs/tcp_mtls_repro --pki-dir outputs/tcp_mtls_repro/pki`
- 回归测试：14/14 通过，包含本机帧编解码与阈值辅助测试，日志 `outputs/verification/emergency_unittest.log`。

**依据等级：a（本次实际运行的原始 JSON/CSV/服务端记录与独立复跑日志）；置信度：高，仅限该本机 TLS1.3 回环配置；真实端云链路未核实。**
