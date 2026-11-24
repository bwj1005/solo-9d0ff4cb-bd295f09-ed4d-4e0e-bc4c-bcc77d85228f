# 流式线性回归标定（Flask + SQLite，CPU）

面向小内存机器的校准训练网页：上传两列 CSV（实测值 x、参考值 y），按原行序分组，
逐段读入、累积梯度，每组只做一次带动量更新；随时可暂停，重启后可调小读取上限继续，
跑完结果与不中断训练一致。

## 快速开始

```bash
docker compose up --build -d
# 打开 http://localhost:8000
docker compose logs -f            # 查看运行日志
docker compose down               # 停止（数据在 calibration-data 卷里保留）
```

数据卷 `calibration-data` 挂到容器 `/data`：SQLite 库与上传的 CSV 都在其中，
重新 `up` 后可以直接在网页上“继续训练”。

可选环境变量（写在 `.env` 或 shell 里）：

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `APP_PORT` | 8000 | 宿主机端口 |
| `APP_SECRET_KEY` | local-compose-secret | Flask 会话密钥 |
| `APP_MAX_UPLOAD_MB` | 512 | 上传大小上限 |
| `APP_MEM_LIMIT` | 512m | 容器内存硬上限 |
| `APP_CPUS` | 1.0 | 容器 CPU 配额 |

## 标定台：先验收核对，再给工位换系数

在训练台得到“已完成”作业后，打开网页顶部的 **标定发布 / 上线申请**（`/release`）。

1. **首次直接上线**：还没有生效版本时，可直接在首页或标定台选择一个“已完成”作业，
   一键发布为 **v1**，无需验收。
2. **以后换系数必须先验收**：新建上线申请——
   * 选择一个“已完成”的**候选作业**；
   * 上传**实测值 x、参考值 y 两列 CSV**（可带表头、空行跳过，与训练 CSV 同样的解析）；
   * 填写**绝对误差上限** `tol`；
   * 可选“只出结论、手动上线”，默认“核验通过且对照版本仍在用就立即上线”。
3. **两套模型逐行核验**：对每一行计算
   `err = |w·x + b − y|`，误差 `≤ tol` 即该模型在该点合格。
   核验逐行流式进行，任何时刻只保留一行，峰值驻留 1 行，**内存不随行数增长**
   （2 千行与 20 万行的 tracemalloc 峰值均约 21 KiB，见 `scripts/check_release.py`）。
4. **退化判定**：只有“**现用（对照）模型合格、候选模型超差**”才构成阻断性退化。
   命中后记录并在详情页列出 **第一处的 CSV 行号（同时给出去掉表头后第几个数据行）、
   该行 x/y、现用模型误差与候选模型误差**，申请置为 `rejected`，**现用版本与系数保持不变**。
   两套模型都超差的历史点只计数、不算本次退化。
5. **对照版本仍在用才能上线（CAS）**：通过结论与“插入新版本 + 切换生效指针”在同一个
   `BEGIN IMMEDIATE` 事务内用
   `UPDATE active_state ... WHERE id=1 AND version=?` 比较并交换，
   对照版本已被别人换掉时绝不覆盖。
6. **多申请并发 + 换版复核协议**：核验扫描期间不持有全局锁/写事务，因此一个申请在核验时，
   其他申请仍可并行核验并上线。每个核验轮次在开始时钉住当时的生效版本与系数，收尾事务里比对：
   * 收尾前现用版本没变：出结论（退化→驳回；通过→待上线或 CAS 上线）；
   * **首轮结束前发现版本已换**：用**同一份 CSV** 对新版本（系数从事务内读出并钉住）
     **自动复核一次**；
   * **复核期间再次换版**：申请置为 `returned`（**退回**），不上线，可用同一 CSV 按当前版本重核。
   两个申请基于同一版本同时收尾时，只有一个 CAS 成功发布；负者观察到换版后自动复核一次再发布，
   不丢更新。

### 工位固定接口

无需参数、只读 JSON，返回当前生效的**版本号和系数**。主路径：

```
GET http://<主机>:8000/api/workstation/coefficients
```

返回示例：

```json
{
  "active": true,
  "version": 3, "model_version": 3, "active_version": 3, "current_version": 3,
  "w": 1.0, "b": 0.0,
  "k": 1.0, "a": 1.0, "slope": 1.0, "intercept": 0.0,
  "coefficients": {"w": 1.0, "b": 0.0, "k": 1.0, "a": 1.0, "slope": 1.0, "intercept": 0.0},
  "coef": [1.0, 0.0],
  "run_id": 5, "source": "application", "updated_at": "..."
}
```

尚未首次发布时返回 HTTP 200 且 `"active": false, "version": null`。
为兼容不同工位端的命名习惯，同一响应还挂在若干别名上：
`/api/active-model`、`/api/model/current`、`/api/coefficients/current`、
`/api/station/coefficients`、`/api/v1/workstation/coefficients`、
`/api/station/<id>/coefficients`、`/api/workstation/<id>/coefficients` 等。

### 申请相关 HTTP/JSON

| 方法与路径 | 说明 |
| --- | --- |
| `GET /release` | 标定台页面：当前版本、首次直接上线、新建申请、申请记录、版本历史 |
| `POST /release/first` | 表单字段 `run_id`：无生效版本时直接上线一个已完成作业 |
| `POST /applications` | `multipart/form-data`：`candidate_run_id`、`tolerance`、`csv`、可选 `auto_publish`；请求内核验完后 302 到结论页 |
| `POST /api/applications` | 同上，返回最终申请 JSON（201；结论看 `ok` 与 `application.status`） |
| `GET /applications/<id>` | 申请详情页（第一处退化行号/双误差、复核报告、上线/重核/删除） |
| `GET /api/applications[/<id>]` | 申请列表 / 详情 JSON |
| `POST /applications/<id>/publish` | 对 `passed` 申请做带基线 CAS 的手动上线 |
| `POST /applications/<id>/rerun` | 退回/中断/驳回后用同一 CSV 按当前版本重核 |

申请状态：`queued | verifying | rechecking | passed | rejected | returned | online | interrupted | failed`。
进程重启时，残留在 `queued/verifying/rechecking` 的申请会被标成 `interrupted`，可在页面一键重核。
已被版本或申请引用的训练作业不能删除（系数快照与核验审计需要保留）。

## 使用流程（训练台）

1. 首页上传 CSV，填每组样本数、单次读入行数上限、学习率、动量、初始 w/b。
   表头可有可无（`x,y`、`实测值,参考值` 均可）；空行跳过。
2. 训练详情页可设“读完 N 段后暂停”或“完成 N 组更新后暂停”（留空则跑到结束），点开始。
   “段”是单次读入上限对应的块，“组”对应一次参数更新。
3. 需要主动暂停时点“主动暂停”：当前读取段结束后立刻落盘暂停，**下次从下一行继续**。
4. 暂停状态可把“单次读入行数上限”改小（例如 200 → 3）再“继续训练”。
5. 页面实时显示更新次数、已计入样本数、组内已读未更新行数、w/b、动量 v_w/v_b、
   峰值驻留行数与进程峰值 RSS，下方是可复核的逐次更新审计表。

## 算法与内存

模型 `ŷ = w·x + b`，平方误差。每组连续 `group_size` 行（末组不足也更新）：

```
g = mean(2·(w·x + b − y)·[x, 1])
v = momentum·v − lr·g
w, b += v
```

每次读取最多把 `chunk_limit` 行放进临时列表，逐行累加进组内梯度/损失，随即丢弃该列表。
峰值驻留样本数为 `min(chunk_limit, group_size)`，与文件大小无关；模型状态只有几个 double。
每行读取有 1 MiB 硬上限，畸形超长行会报错而不是吃光内存。

## 断点与一致性

SQLite 以 WAL + `synchronous=FULL` 运行；参数、动量、已计入样本数、更新次数和
组内累加器都在同一行。两种提交：

* **更新提交**（每组一次）：参数、动量、`samples_done`、`updates_done` 与一条审计记录
  在同一事务里写入 —— 一次更新要么完整生效，要么完全不生效。
* **暂停提交**（仅主动暂停，发生在读取段边界）：把组内部分梯度/损失与文件偏移
  `next_offset` 一并写入 —— 主动暂停后从下一行继续，**不重读任何行**。

意外退出不会执行暂停提交，因此从最近一次组边界重启：已计入的组绝不重读，
只有未完成的那一组重读一次（≤ 1 组）。启动时 `recover()` 把残留的 `running`
标成“意外中断”，网页上点“继续训练”即可。

浮点一致性：每行按文件顺序逐行累加进运行和，SQLite 存 IEEE-754 double，
所以读取段大小变化、暂停次数多少都不会改变舍入，续训与不中断结果逐位相同。

## 目录

```
app/            Flask 页面、上传、训练后台线程与标定发布路由（单进程，SQLite）
trainer/        引擎（CSV 扫描、分段读取、更新、恢复、审计）、标定发布协议 release.py 与 CLI
scripts/        gen_data.py 造数；verify.py 两种中断的对照验证；check_release.py 标定协议自检
tests/          unittest：分组/内存/暂停/崩溃/网页流程 + 标定验收/换版并发
```

## 验证

容器内跑全部单元/网页测试（镜像里已带 `tests/`）：

```bash
docker compose build
docker compose run --rm --entrypoint python calibrator -m unittest discover -s tests -v
```

或本机（Python 3.11+，先 `pip install -r requirements.txt`）：

```bash
python3 -m unittest discover -s tests -v
```

当前共 52 个用例：原训练引擎/网页 35 个（分组与末组不足更新、空行/无表头/坏数据、
`chunk_limit` 内存上界、逐位等于不中断参考训练、N 段后暂停、暂停按钮、
调小读取上限续训、组中注入崩溃、子进程 `SIGKILL` 硬杀后续训、
网页上传/暂停/删除/重启恢复等），新增 `tests/test_release.py` 17 个，覆盖：
首次直接上线、无生效版本/未完成候选的拦截、第一处退化的物理行号与双误差、
无表头行号、容差 `<=` 边界、通过即 CAS 上线、手动上线与过期基线拒绝、
换版触发一次复核、复核期间再换版退回、两申请同基线并发收尾（版本不丢、负者复核后上线）、
长核验不阻塞其他申请、`tracemalloc` 内存不随行数增长，以及网页全流程与工位接口/别名。

另提供不依赖 Flask 的叙述式自检脚本，会真实起线程演示“合格点变超差”
“两申请核验时换版 → 一者自动复核后上线”“复核时再换版 → 退回”和内存峰值：

```bash
python3 scripts/check_release.py
```

两种中断的端到端对照（生成数据后各跑一次，结果逐位对比不中断训练）：

```bash
python3 scripts/gen_data.py /tmp/cal.csv -n 50000
python3 scripts/verify.py --mode pause --data /tmp/cal.csv --work /tmp/v-pause
python3 scripts/verify.py --mode kill  --data /tmp/cal.csv --work /tmp/v-kill
```

实测输出（50,000 行 / 每组 2,000 / 每段 100）：

| 模式 | 中断点 | 续训后更新/样本 | 与不中断最大差 | 审计 |
| --- | --- | --- | --- | --- |
| `none` | — | 25 / 50,000 | 0（逐位相同） | 通过 |
| `pause` | 2 组 + 200 行部分组已落盘 | 25 / 50,000 | 0（逐位相同） | 通过 |
| `kill` | 2 组已提交，组中 `os._exit(9)`；重启后段上限 100→1 | 25 / 50,000 | 0（逐位相同） | 通过 |

`pause` 校验“部分组累加器已持久化、偏移恰好对应只读一次的行数”；
`kill` 校验“只剩整组边界、未完成组回退、最多重读一组”。

内存实测（2,000,000 行 / 38 MB CSV / 每组 100,000 / 每段 500）：
子进程峰值 RSS ≈ 20.5 MB，与 50,000 行时的 ≈ 20 MB 基本相同；
数据库里记录的 `peak_rows_held = 500`。纯 Python 解析约 29 万行/秒（预热后），
200 万行整轮约 20 秒。

