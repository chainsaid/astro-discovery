# Experience log

Durable lessons accumulated while building and running this project. The VM and
session state are ephemeral — this file is the canonical store. Every significant
task ends by checking whether it taught something that belongs here.

Entries are dated, one line each, with the context that taught them. Entries that
later prove wrong are struck through with the evidence, not silently deleted.

## Survey/science methodology

- 2026-12-15 — **Power model before launch.** No mining campaign starts without a written expected-yield calculation (area x density at depth x end-to-end efficiency), including what the null result would mean. The v2 pilot's expected yield was 0.1-0.25 objects; zero leads was the most likely outcome and is nearly uninformative. (taught by: `docs/mining-pilot-retrospective.md`)
- 2026-12-15 — **Detection is not confirmation.** TNO-2-like injections: discovery detection 20/20, end-to-end recovery 2/20. Investment belongs at the leak — discovery-epoch velocity precision, which sets followup fan cost. (injection + v2 campaign)
- 2026-12-15 — **Architecture bias is science bias.** Multi-year same-sector geometry systematically excludes fast/nearby movers (they exit the sector footprint). Any survey geometry must document which population it cannot see. (v2 target_coverage_incomplete outcomes)
- 2026-12-15 — **The real discovery filter is global orbital consistency, not detection significance.** Scan S/N cannot reject chance velocity alignments of noise peaks (the field-008 false lead passed every scan-level gate at score 19.6). Mosaic-path leads must pass oracle-controlled orbital validation before being reported. (PRs #44/#45/#46)
- 2026-12-15 — **n=1 is not calibration.** Synthetic injection is not a substitute for blind recovery of multiple known real objects. A positive control ensemble is required before efficiency numbers mean anything. (retrospective)

## Validation practice

- 2026-12-15 — **Oracle-first falsification.** Every falsification test must pass on a known-positive control before its verdicts on real data mean anything. Chi2 minima seeking parabolic e≈1 boundaries is generic optimizer behavior, not evidence — even the oracle does it. (PR #45 review rounds)
- 2026-12-15 — **Calibrate precision parameters, never assume them.** The rate noise was initially assumed 1e-4 deg/day; oracle calibration measured ~1e-3, a 10x difference that inverts verdicts. (PR #45)
- 2026-12-15 — **Local consistency is not global consistency.** Segment-wise linear linking passed the field-008 chain; global orbital physics falsified it. A chain has no standing until the global physical test passes. (PR #44)
- 2026-12-15 — **Validate architecture on one sample before batch.** The v0 fixed-window design was fundamentally wrong for movers; 10 fields of compute ran before the mosaic pivot. Batch only after a single-field end-to-end proof. (v0 pilot)

## Engineering practice

- 2026-12-15 — **No silent fallbacks that re-admit rejected data.** A scan-candidate fallback silently re-included consistency-rejected candidates. Candidate populations must be explicit. (PR #46 review)
- 2026-12-15 — **Transient states never enter caches.** Caching `scans_incomplete` made resumed runs skip followup forever. Only terminal outcomes are cacheable. (PR #47 review)
- 2026-12-15 — **Stage files explicitly, never `git add -A`.** An immature config file was swept into a calibration PR. (PR #46)
- 2026-12-15 — **Structure beats discipline.** Rules enforced by tests/schemas/state machines (investigation closure, catalog validation) actually hold; rules that rely on the operator remembering do not. Prefer encoding a lesson into infrastructure over writing it down. (investigation tracker, catalog validation)
- 2026-12-15 — **External archives have maintenance windows.** ESA Gaia went down mid-campaign; the MAST mirror (row-identical, validated) is now the permanent fallback. Prepopulate caches for long campaigns. (v2 campaign)
- 2026-12-15 — **Plan disk lifecycle for regenerable data.** 44 GB of re-downloadable FITS filled the disk mid-run. Raw acquisitions are regenerable; artifacts are not — delete the former freely. (v2 campaign)

## Round-2 additions (2026-12-15)

- 2026-12-15 — **Small-sample ROCs lie.** An 8-noise-candidate same-field ROC made the chi2 gate relaxation look free; the 26-candidate production sample showed noise pass nearly tripling. Tradeoff claims need the full noise ensemble, always. (chain-gate-roc vs production noise sample)
- 2026-12-15 — **Injection positions/velocities must not sit on scan grid nodes.** First refinement validation used on-grid truth, making coarse errors artificially zero and the measurement meaningless. Off-grid truth is required for any precision measurement. (velocity-refinement-validation rerun)
- 2026-12-15 — **Noise floors cannot be refined away.** Sub-grid interpolation of a noise-shifted peak just follows the noise. If median error is already below grid quantization scale, precision is noise-limited and only more signal/baseline helps. (velocity-precision item 3)
- 2026-12-15 — **Positive controls must be selected inside the search domain, not just the sky footprint.** The oriented scan's velocity cone and the footprint-crossing time exclude most catalog objects before detection is even possible. Control selection needs ephemeris-predicted domain membership. (positive-control inconclusive result)
- 2026-12-15 — **Preflight depth measurement is cheap insurance.** 2-10 minutes of injection testing per field-epoch would have flagged the v2 heterogeneity before the campaign. Now a standing requirement for any powered campaign. (ten-field depth map)

## Powered-pilot-v3 operations (2026-12-15)

- 2026-12-15 — **TESScut cutouts are not byte-stable across downloads.** Re-downloading the same sky/sector yields different bytes (header timestamps), which breaks sha256 provenance chains. Never delete a fits whose scan products you keep: compress with gzip instead (fits compress to ~32%), decompress on demand, bytes preserved exactly. Where deletion already happened, the self-healing rescue is rescan-from-new-bytes, not silent hash bypass. (v3 disk policy)
- 2026-12-15 — **Disk is a flow-control problem at campaign scale.** 132 extended-mission cutouts ~100G cannot coexist on a 124G disk. Acquisition must be supervised (pause below threshold), scan products are tiny (5MB) while raw fits are huge, and mosaic followup fits must be freed the moment a candidate reaches any terminal outcome — terminal-error candidates alone held 44G of dead weight. (v3 campaign)
- 2026-12-15 — **Cache keys that include file hashes make solver consistency load-bearing.** injection preflight ran the ePSF subtraction twice because the default solver differed from production scans; aligning epsf_solver turned preflight from expensive-recompute to cache-hit. (injection_recovery fix)
- 2026-12-15 — **Preflight pays for itself immediately: depth really is per-field.** First 26 v3 fields: 19 depth-validated, 7 degraded including three catastrophic (0-1/9 recovery). ~27% of fields would silently contribute near-zero power without the measurement. (v3 preflight interim)
- 2026-12-15 — **Decompression leaks hide in cache-hit paths.** The preflight driver decompressed the gz archive on every loop cycle even for fields whose results already existed, and the skip path never cleaned up: 40+ GB leaked per incident, twice. In any disk-touching loop, check the cache before touching bytes, and pair every temporary file with a finally-block plus an independent sweeper. (v3 preflight tempfile incident)
- 2026-12-15 — **MAST rate-limits parallel cutout campaigns.** Three concurrent confirmation shards downloading multi-hundred-MB mosaic windows triggered HTTP 429 and mass download failure; the failures materialized downstream as missing-zip FileNotFoundErrors misclassified as retriable internal_errors. Acquisition concurrency is a first-class resource budget alongside disk and GPU. (v3 phase B)
- 2026-12-15 — **Retry loops only converge when terminal states are terminal.** Candidates whose response cannot support chaining ("not a positive quadratic peak", "outside the distance grid") are deterministic failures; as internal_error they were retried forever, redownloading gigabytes per cycle. Classifying them `unchainable_response` unblocked convergence within an hour. (v3 campaign)
- 2026-12-15 — **Restart storms duplicate workers.** Every crashed-and-rewrapped loop accumulated duplicate driver instances that then collided on the same field directories. Kill by explicit PID list, verify one-worker-per-shard by environment inspection, and flock-protect wrapper loops from the start. (v3 operations)
- 2026-12-16 — **Operations infrastructure belongs in the repo, never in /tmp.** A VM restart wiped the entire fleet of shell loops supervising the campaign (shard wrappers, watchdogs, cleaners); work silently stopped until noticed. Anything that must survive a restart goes in the repository or a persistent home path, and a single consolidated daemon beats a fleet of shell loops. (v3 supervisor rebuild)

## Round-3 additions (2026-12-16)

- 2026-12-16 — **Price confirmation fans in bytes and scan-time, not window count.** The v3 followup windows are full-frame 85×85 cutouts (~1.5 GB each, sector-dependent): a "40-window fan" is 60 GB of downloads plus 40 full-frame GPU scans — more expensive than the entire 3-epoch discovery that produced the candidate. The cap-48 lift, motivated by window-count reasoning, was economically reversed once the byte volume was measured: fans beyond 24 full-frame windows are documented untestable on current hardware. The real lever is right-sizing windows to the actual position uncertainty (hardcoded 85px today) plus the velocity-precision improvement already documented. (round-3 cap-48 experiment reversal)
- 2026-12-16 — **Cache-compression is only safe when restore is transparent.** Compressing window cutouts broke running drivers whose cache validation expected plain files; every gzip lifecycle needs a restore-on-access hook inside the consumer (acquisition and mosaic assembly both), deployed *before* the compression starts. (v3 window compression)
- 2026-12-16 — **Lifecycle cleanup must be owned by the process that knows the lifecycle.** The supervisor deleting "duplicate" decompressed raws by file-pattern guesses crash-looped batches whose mosaic scans exceed any activity-guard window; the correct owner was the campaign driver's own finally-block. External watchers guessing from file ages and mtimes will always eventually delete a file that is actively needed. (v3 supervisor raw-deletion vortex)
- 2026-12-16 — **Parallelism that doesn't parallelize the bottleneck only multiplies the working set.** Downloads were already machine-serialized by the rate-limit semaphore and scans serialize on the single GPU, so three campaign shards produced no throughput but tripled the disk working set — repeatedly filling the disk. One shard is strictly better here. (v3 shard reduction)
- 2026-12-16 — **Stopped-process management needs adoption semantics.** A SIGSTOP-based disk-pressure throttle deadlocked because with drivers frozen no new compressible data appeared, so the resume threshold never fired; and a restarted supervisor orphaned already-stopped drivers it didn't know it owned. Any throttle needs a time-based forced resume and must adopt processes stopped before it started. (v3 throttle deadlock)
- 2026-12-16 — **Economic verdicts must record the price they were decided at.** `cost_skipped` outcomes counted as coverage regardless of the window cap in force, which would have made the cap-48 lift a silent no-op for exactly the candidates it meant to recover; the coverage check now parses the cap out of the recorded reason. Any skip/pass decision whose validity depends on a tunable parameter is only terminal relative to that parameter's value. (round-3 coverage logic)

## Round-3 sweep additions (2026-12-17)

- **Write every machine-read JSON atomically (tmp + rename).** VMs die
  mid-write; a truncated outcome/batch file silently invalidates hours of
  completed work and can deadlock retries. Non-atomic writes are corruption
  bugs waiting for the next kill.
- **Session sleep kills compute campaigns.** Batch units were tens of
  minutes; VM restarts were hourly. Progress was net-negative until the
  session stayed continuously active. Long-running local compute must
  either fit inside wake windows or be kept alive deliberately.
- **A retry loop that cannot succeed is worse than a terminal failure.**
  Provenance-mismatched cutouts and deterministic GPU OOM both produced
  infinite internal_error cycles that looked like "transient" for days.
  Classify deterministic physical ceilings (hardware memory, noise-floor
  velocity precision) as terminal outcomes with the reason recorded.
- **Safety guards need a production recovery path.** The provenance
  mismatch raise was correct for development but in production it must
  re-acquire, not deadlock: the plan is the source of truth, caches are
  disposable.
- **Control loops are only as fast as their slowest cycle.** A supervisor
  whose cycle is dominated by multi-GB gzip cannot throttle/resume drivers
  responsively; size cycle budgets to the control requirements.
- **Verify monitoring queries against real data before trusting them.**
  The sub-threshold chain watch read keys that exist only at batch level,
  not outcome level — the watch was silently blind. Any automated guard
  must be tested against a known-positive fixture.

## Round-4 oracle validation (2026-12-17)

- Cross-archive confirmation velocity transfer is catastrophically nonlinear: geocentric apparent rates at opposition-season epochs can exceed heliocentric chain rates by 6.5x (measured 50.6 vs 7.8 arcsec/day for TNO-2 z2023). Any confirmation scan must parameterize its velocity grid by heliocentric distance, never copy discovery-instrument velocities. Validated experimentally in the z2023zr cube: z collapses from 8.06 to noise at just 0.5 arcsec/day velocity error (artifacts/ztf-oracle-velocity-response.json).
- Velocity tolerance scales inversely with season baseline: long ZTF seasons demand sub-arcsec/day velocity accuracy, which makes unconstrained distance grids uneconomical (sub-AU spacing). Use the discovery-side distance posterior to narrow the grid, or hierarchical short-baseline sub-stacking with second-stage linking.
- Oracle-first validation pays for itself before compute: the naive architecture would have failed silently on every real candidate, indistinguishable from "no objects exist". Measure the transfer geometry in real archive data before any pilot.
- Linear propagation of discovery positions across multi-year baselines is dominated by unmodeled curvature/parallax systematics (measured 2168 arcsec miss over 3.9 yr for TNO-2), not statistical fan width — fan sizing must use distance-parameterized propagation machinery.

## 2026-12-17 VM-state preservation before session rollover

VM 磁盘随时可能销毁。会话收尾时的状态整理规则：派生数据分层归档——(1) 不可再生的 JSON 派生层（扫描指标/响应计划/战役结果/MCMC链）体积小，打包上传到 GitHub release asset（见 tag round4-derived-layer-2026-12-17，33MB/3068文件，解压回 experiments/tess-tno2-sector19/ 即恢复）；(2) 可再生的原始数据（TESS 帧、Gaia ecsv 缓存、ZTF cutout）不归档，重新下载即可；(3) 扫描 npz 数组（4.1GB）可重跑扫描再生，不归档。教训：gaia-cache.ecsv 类缓存文件体积会淹没真正有价值的小 JSON，打包前必须先按类型分层统计大小，不能整目录打。

## 2026-12-17 ztf-confirmation pipeline build traps (item 19)

1. tesscut FITS 的 WCS 在 hdul[2]（aperture ImageHDU）里；hdul[1] 是 BinTable，对它建 WCS 不报错但会静默输出"像素坐标原样返回"的假天体位置——xi/eta 直接变成几十度的荒谬值。凡是从 FITS 取 WCS 必须断言输出是真实天球坐标（crude check: pixel_to_world 中心像素应落在 center_ra/dec 角分级以内）。
2. tesscut 重下载不是比特一致的（fits_sha 对不上原始记录），但天体测量学内容确定——provenance 上 sha 只能当参考，不能当校验。
3. 跨档案传播的星历必须分裂：反演用 TESS 星历（扫描在 TESS 像素系），传播到 ZTF 历元必须换地心/站心星历。TESS 轨道离地心最远 0.0025AU，TNO 距离上误差 10 角秒级，超扫描容差。
4. 快移动体（~90"/day）一季内跨多个 ZTF 象限：单象限获取天然碎片化，边缘裁剪普遍存在。NaN 填充到统一形状比丢弃好——中心区域完整即不损目标，逆方差机制天然把 NaN 当零权重。footprint 预检和下载失败要结合用：传播位置在参考历元验证（应复现检测位置，角秒级）后才可信。
5. IRSA TAP 大时间跨度查询服务端超时；按季/年切片小盒查询是可靠模式（记忆中原有，本次再次验证）。

## 2026-12-17 ztf-confirmation scan artifact mode (field-009 rank-3)

z=93 margin +89 的"强信号"被逐帧通量检验证伪：全部信号来自单一帧（+55d 通量 24000，其余帧噪声级 ±100）。移动取景机制的结构性强弱点：切片中心跟踪轨迹，亮星只要在某一晚靠近轨迹就会在该帧中心叠出假峰。教训制度化：**shift-stack 的 z 分在低帧数下被单帧污染物主导，z 本身永不构成证据；每候选必须出逐帧通量一致性统计（真实移动源在所有帧亮度近似恒定，污染物只在一帧）**。这同 field-029 的教训同构——显著性统计在任何档案里都不等于证据，全局一致性才是。另外曝光选择必须验证传播位置在硅片内（本轮有 2/21 帧位置出界仍入了 cube）。

## 2026-12-17 wrong-data-product root cause (the session's deepest bug)

ZTF 确认扫描最初下载的是科学像(sciimg)而非差分像(scimrefdiffimg)。科学像 median 2670 ADU 满天星，
±5σ clip 把整帧削成平顶、强单帧 mask 逻辑是为"低于单帧极限的暗目标+差分像"设计的，两个机制叠加导致：
注入的合成移动体被当假源 mask/clip 干净（z≈0），静态亮星反而叠出 z93 假信号。注入测试把这个不可见 bug 逼到明处——
又一次验证"没有注入对照的扫描结果不可信"。规则制度化：**接入任何新数据产品时，先验证像素统计量（中位数/噪声分布）
符合该产品类型的预期（差分像中位数应≈0），再相信任何扫描输出；注入恢复测试是扫描器改动的强制验收。**
二审判决：换差分像后 z93 塌缩到 z4（噪声水平），单帧"亮星"实为未减去的静态星——同一候选在正确数据上终审证伪。

## 2026-12-17 batch operations lessons (round-4 pilot)

1. `gh pr merge --delete-branch` 会把本地 checkout 切到落后于远端的 main，工作树里的新代码文件随分支消失——后台批量进程随后全部"can't open file"崩溃。合并后立即 ff-only 更新或切新分支。
2. IRSA 切图服务对硅片外位置报 500（不是 404），且重试是纯粹浪费——区分永久性失败(404/500)与暂时性(429/503)是批量吞吐的关键；负缓存把每候选下载时间砍半以上。
3. footprint 预检必须在下载前——用角点多边形、RA 回绕安全。宁可保守（少帧）不可错坐标。
4. 黄道场 dec < -30 的候选 ZTF 几何上不可覆盖——这是外部硬约束不是 pipeline 失败，南部天区需要 DECam/Blanco。

## Round-5 战役工程经验（2026-12-18）
1. 阶段指纹的 code_inputs 包含整个 mining 包的哈希——战役中任何包内代码编辑（包括新增文件）会使全部已完成的 acquire 指纹失效，触发全盘重新下载。战役期间冻结包代码；长战役前把"要改的代码"一次性改完。 instrumentation 层的教训值一次全盘重下（24 历元×2 轮）。
2. 单历元失败必须隔离而不是杀死流水线：cupy nanmedian 对空/全 NaN 输入抛 ZeroDivisionError（本质是数据质量问题不是 GPU bug），1500 历元规模下零星失败必然发生。`--continue-on-failure` + 失败级联（chain/triage 缺输入自然失败）是正确架构；triage-index 类聚合器对部分失败的脆弱性仍是已知缺口。
3. 流水线的规模瓶颈从来不在算力：扫描本身 0.1-0.3 秒/历元（GPU），成本全在数据获取（约 1GB/历元，44秒）和 ePSF 星光扣除拟合（扫描阶段墙钟的主要部分）。工程优化应当全部压在下载吞吐和流式磁盘管理上。
4. 流式执行的排序约束：chain 阶段的输入包含原始 FITS（不只是扫描指标），因此原始文件只能在该场 chain 完成后删除，不能扫完就删。按场交错执行（而非按阶段种类批量）才能把磁盘峰值约束在个位数场的量级——runner 默认的全局阶段排序在战役规模下会爆仓。
5. 每场端到端实测成本：4.8 分钟（3 历元下载+扫描+链+分诊+删除），3 并行分片约 12 场/小时/分片。100 deg²（420 场）总墙钟约 11-12 小时。

## Round-5 战役执行教训（2026-12-19，87.5 deg² 战役收官）

6. VM 休眠经济学：会话闲置即休眠、全部计算停止——提醒巡检模式（2小时一次）下战役吞吐只有约 5-10 场/小时，保持会话在回合内持续唤醒后翻倍到约 20 场/小时。长时间无人值守计算的正确姿势：会话保持唤醒为主、cron 看门狗（5分钟 tick 重启死进程）为辅、提醒巡检做兜底。免费会话的等待循环对用户零成本。
7. 整历元质量拒绝（"no usable residual bins remain after quality rejection"）是数据事实不是 pipeline bug——scattered light 污染的历元没有任何信息可提取。正确的终局化处理：链路验证机器的 `--epoch` 参数本就是可变长的，直接用健康历元补跑链验证即可，零代码改动救回 4/5 残缺场。下次设计时扫描应当对全拒绝历元产出合法空结果而不是抛异常（已列为跟进项）。
8. 零产出战役的终局收割清单：watchdog 清理 → 残缺场补救 → 原始数据清盘 → 派生层打包（排除 npz/fits/ecsv，扫描+链指标 json 才是不可再生资产，本战役 24MB 压缩包）→ release asset → 调查清单闭环 → 报告。顺序错了会丢数据或多花存储。
9. 噪声链的群体统计本身是有价值的验证证据：142 条形式链全部 chi2/dof ≥ 156，和真天体预期 ≈1 之间有 15-150 倍的死刑区间——链路检验在实战规模上没有模糊地带。零人工干预意味着架构可靠性的主要不确定性已经不在链级判决，而在单历元检测完备率（注入标定的战役级推广仍是空白）。

## Round-6 lessons

10. **Cartesian-product all-epoch chaining is a silent design kill for moving objects.** `link_candidates` forms chains over every epoch; an empty epoch yields zero chains, and movers outside one epoch's cutout can never chain at any brightness. Noise candidates exist in every cutout by construction — so every chain the machinery ever produced was guaranteed noise. Any chaining design must be pair-tolerant, and the epoch-coverage requirement must be explicit in discovery-level review. Caught only because injection testing generated zero usable tracks — again the injection oracle forced out an invisible flaw.

11. **Validate geometry noiselessly before spending flux.** The displacement-vs-cutout statistics cost minutes and decided the entire interpretation; flux ladders are hours. Order of measurement matters: geometry first, then flux conditional on accepted subpopulations.

12. **Batch archive downloads can trigger host-level egress blocks.** After round-4's thousands of ZTF cutout requests, ipac.caltech.edu became unreachable from the VM (verified up globally) — consistent with rate-limit banning. Throttle batch archive access (spacing, parallelism caps), prefer bulk/quota-aware endpoints where they exist, and treat watchdog-armed resumable drivers as standard so a block costs time, not the campaign.

13. **Scan sensitivity saturates: matched-filter over hundreds of frames detects movers far below per-frame pixel noise.** Completeness becomes geometry-dominated, which simplifies density-limit conversions but means cutout size and epoch spacing — not depth — are the design levers for discovery volume.

## Round-7 DECam 适配经验（2026-12-21/22）

10. 逆方差加权在稀疏多历元数据上会结构性失效：重投影帧间 iv 差异达 2000 倍，"匹配滤波"退化成单帧探测器——正中宇宙线单帧事件下怀。正确默认是等权 z 组合 + 单帧 z 封顶（zcap=5）：噪声地板可达高斯理论值，注入恢复精确。教训推广：任何跨仪器的 stacking 都要先验证各帧权重分布的均匀性。
11. 硬截断（clip-sigma）不能作为伪影防御——被削平的宇宙线信号在 chi2 检验里看起来"很一致"，截断破坏了 veto 的证据基础。防御必须在统计量内部（封顶/降权），不能在前处理。
12. DECam 厚硅片的宇宙线不是尖点而是扩展团块（10-16px，比 PSF 宽），存在于原始帧而非减除产物，单帧可出现多个——形态学区分不可靠，只能靠多帧一致性统计拒绝。
13. 静态源掩膜的正确目标不是"亮星"而是"能产生超噪残差的源"：阈值 60 噪声 sigma 以上 + 持续伪影像素（mean-abs-residual > 2x median）合并掩膜只需遮 1.9% 像素。持久伪影掩膜是自校准的，与成因无关。
14. 数据侦察优先于算法假设：DES 超新星巡天的滤片轮换节奏意味着"连续几夜每晚多帧同滤片"的数据根本不存在——跨夜序列必须按滤片跨夜合并（2015-11 窗口 i 带 8 帧/16 天）。先摸清档案节奏再设计验证方案，否则会下载一堆用不上的数据。
15. 生产架构由此定型：静态参考用全部历史同滤片帧（中位数噪声随帧数下降，天空不动），扫描只用紧凑时间窗口内的帧（运动保持线性+不出图）。深参考 + 窗口扫描，两者帧集分离。

16. **重投影插值污染噪声统计（课课相连的最终答案）**：bilinear 重投影让白噪声产生 0.46 的 lag-1 自相关、视在方差缩到 0.52——独立像素假设下的卷积噪声方差被低估 2 倍以上，z 统计量系统性虚高，且空间上不均匀（边缘更糟），任何"分区噪声估计"都修不好。**正确解法是从源头换成最近邻重投影**（order=0）：噪声严格保持白（自相关 0.000，std 1.001），代价仅 0.5px 以内对齐抖动（相对 2-5px PSF 可忽略）。教训：信号链里任何重采样步骤都要检查它对噪声做了什么，不只是对信号做了什么。
17. **经验 z 校准的方向陷阱**：用实测 z 分布 MAD 反推膨胀因子修正 iv 时，iv 该乘 factor²（噪声变大→z 变小）。方向搞反会把 z 放大两倍还自以为校准了——验证校准时必须重新测校准后的 z-std 是否真回到 1，不能只做一半。
18. **切片面积决定猎场**：512px DECam 切片只有 0.0014 deg²，主带小行星期望 0.001-0.003 个——盲扫在几何上必零。下载成本与切片大小无关（档案按整帧分发），**正确做法是每次下载抽出最大面积**。CCD 宽 2046px 是尺寸上限的硬约束（2048 切片永远提取失败）。
19. **速度网格要按目标距离分型**：15 AU 以远慢速目标 ±40 px/day 细密网格；主带天团在 opposition 附近 -27..-76"/h ≈ 2500-7000 px/day，需要 ±5000 粗网格。短基线（1.4h）速度分辨率本征差，粗网格不损失任何东西。SkyBoT 圆锥查询是扫描前的必备侦察——同一场里有没有已知天体、多亮、多快，一查便知，是最便宜的阳性对照。

20. **卷积渗漏污染覆盖边缘**：有效性掩膜必须先按核半径腐蚀再卷积——否则核把有效通量带进空洞边缘，那里的噪声统计完全破坏，扫描榜首全是这种边缘假象（曾出现假 10.2σ"命中"）。
21. **巡天扫描数据的覆盖经济学**：全帧覆盖比例常常不到 10%（像素有 3+ 帧覆盖）；密度深度双优的猎场是凝视型序列，不是巡天扫描。选择猎场先查覆盖直方图再决定下载。
22. **阳性对照要挑慢速已知天体**：快速主带天体过夜横穿出参考帧，median 位置出界就永远扫不到——这是几何盲区不是灵敏度问题。慢速目标（TNO 速度）无此问题。

## Lesson 23: median subtraction is statistically degenerate at low coverage (round-7)

With coverage 2-3 frames, the per-pixel median CANNOT reject artifacts: a cosmic ray or misalignment dipole in one frame becomes the median itself, so artifacts enter the sky reference and residuals across all frames. Measured on real window data: cov2-3 pixels have 90-93% beyond 3 sigma vs 0.5-1.3% at cov4+ (z-std 1.8-3.7 vs ~1.0). Fix: scan only coverage>=4 pixels. Cost in deep-field geometry: ~32% of area, but that area was noise-poisoned anyway.

## Lesson 24: exact-zero residuals are mostly legitimate data (round-7)

Median subtraction produces exact zeros whenever a frame coincides with the median (certain at odd coverage for the median frame). Blanket zero-exclusion cost 18.5% of valid coverage. The ONLY truly invalid exact zeros are coverage-1 self-subtractions — discriminate on (coverage==1 AND zero), not zero alone.

## Lesson 25: scan-noise medians can saturate even when per-frame z is white (round-7)

A scan can show median-of-maxima 7+ with 15-28% of rows above 8 even when per-frame z-std measures ~1.0. Per-frame spatial whiteness does NOT guarantee track-level gaussianity: heavy-tail artifacts (even at 1% per-frame rates) dominate sums over millions of pixel-positions × thousands of velocities. Diagnose at scan level with injection separation tests, not per-frame statistics alone. The zcap parameter is the lever on artifact-tail contributions; tuning must be injection-calibrated per data regime (nuse 4-8 multi-night windows are intrinsically weaker than 14-frame single nights).

## Lesson 26: catalog census must dedupe processing variants AND use region coverage (round-7)

NOIRLab archive rows multiply-count exposures: raw/ooi/osi processing versions of the same exposure inflate counts ~7x (14 apparent "exposures" per night were really 2). Always dedupe by distinct exposure timestamp, and query coverage over a REGION (radius ~0.35 deg) not exact-point: full-CCD extraction makes every frame valuable across its whole footprint, so point-coverage census massively undercounts usable data (2 vs 18 exposures for the key night).

## Lesson 27: hit multiplicity is the fundamental noise floor of blind scans (round-7)

A full-frame DECam scan explores ~2e11 pixel-velocity tracks. Even 1% per-frame artifact tails guarantee thousands of noise tracks threading artifacts by pure coincidence: (1e-2)^4 x 2e11 = 2000 expected saturated rows. No scan statistic escapes this — separation must come from per-frame artifact suppression at the source, hit clustering (100 hits -> 3-5 real objects), and cross-epoch consistency, not from raising thresholds.

## Lesson 28: galaxy subtraction dipoles mimic moving objects — the dominant false-positive class (2026-12-22)
The first full-CCD dense-night scan (2012-10-20, 14 frames) produced exactly 3 top-significance clustered "objects", all with textbook per-frame consistency (11-12 frames positive flux, combined z 12.7-26.1). ALL THREE were falsified by visual inspection: each sat on an extended source (galaxy) whose frame-to-frame subtraction leaves a wandering dipole; the positive lobe drifts smoothly and the shift-stack threads it into a spurious moving detection with a clean linear fit (residuals ~1px). Key facts: (1) per-frame positive-flux verification does NOT reject them — the dipole positive lobe is genuinely positive in every frame; (2) the wander is smooth, so linear/curved orbit fits pass; (3) static-sky aperture flux at the hit position separates them perfectly: artifacts 38-91 vs random-sky p99 = 2.7 (5px aperture, median-over-frames static image). Mandatory defenses: static-aperture veto in triage (STATIC_ARTIFACT verdict, threshold 10), and visual inspection of raw-frame patches before any candidate is reported. Never report a scan hit as a lead without eyeballing the raw frames — significance means nothing against this class.

## Lesson 29: artifact suppression belongs at the scan input, not just triage (2026-12-22)
Masking bright static cores at triage time only relabels the hits; the same artifacts still saturate the scan statistic and hide the real noise floor. Moving the static mask upstream (empirically calibrated: static median flux > 6 noise-sigmas per pixel, dilated 8px for the dipole wander radius, cost <1% of pixels) and rescanning the same night flipped the hit list from 100/100 galaxy artifacts at robust 9.5 to zero interior candidates at the noise floor. The two remaining artifact populations after galaxy suppression are edge-of-coverage reprojection noise (hits at frame edges, need wider margin or coverage-fraction weighting) and vanilla noise at threshold. A scan is not calibrated until its hit list on real data is empty-or-explainable; only then does a hit mean something.

### Lesson 30: velocity self-consistency is the cross-night linking truth test
SNC2 pair linking (2019-11-22/23) produced 24 two-night chains — all spurious. Decisive test: a real mover shows the SAME speed within a night (scan vx,vy) as across nights (chain fit). Every chain failed: chain/member speed ratios scattered 0.17-51 instead of clustering at 1.0. The cause: edge-of-coverage artifacts recur at the same sky positions both nights (x~2000 px one night, x~34 px the other — the pointing shifted), and the linker fits garbage velocities to noise-level position offsets. Two-point chains fit a line exactly, so chi2 is no defense; self-consistency is. Veto now in link_dense_nights.py (skip members <30 px/day — too coarsely gridded to test; a real slow lead must not die to measurement error). Also: repeated hits at the same sky position across nights with different intra-night velocities are the signature of STATIC artifacts threading, not movers.

### Lesson 31: full-CCD series must be single-CCD — mixed chips poison everything downstream
DECam mosaic CCDs cover DIFFERENT sky. When a target drifts across chip boundaries between exposures, per-frame nearest-CCD extraction mixes chips into one series; their footprints barely overlap, so reprojection onto the reference grid is honestly all-NaN — 12 of 14 frames in the first C1 night. The scan then runs on the 2 survivors with noise median exactly 0.00 and reports zero hits that mean nothing. Detected only because noise scales printed NaN per frame. Fixes: fetcher locks the series to the first frame's CCD (series-ccd-lock.json); cube builder drops epochs with <50% finite overlap. Diagnostic invariant: a healthy scan shows nonzero noise scales for EVERY frame and noise median >> 0; NaN noise scales or zero median = broken input, never a clean sky.

### Lesson 32: faint galaxy dipoles sit below the static veto — suspect band is flux 3-10
Deep-scan (40f) falsification rounds: the TNO-rate slow cluster at static flux 7.5 and fast clusters at 5.5-6.9 all visually falsified as faint galaxy dipoles, well under the veto threshold 10 calibrated on BRIGHT artifacts (37-91). The veto as calibrated only catches bright cores. Treat any UNKNOWN hit with static_flux in 3-10 as suspect-by-default; eyeballing remains the only final truth. Also diagnostic: the same sky patch produced dipole hits in multiple nights with INCONSISTENT velocities (n03: -930,-775; n05: +1030,+1045) — real movers cannot reverse direction night to night; dipole wander can.

### Lesson 33: single-CCD campaigns are 60x undersized — the mosaic is already paid for
Deep-scan campaign verdict math: one DECam CCD is 9×18 arcmin = 0.045 deg², NOT the ~0.5 deg² assumed all along. SkyBoT cone check at field center: ZERO catalogued asteroids in the entire scanned patch — the zero-result campaign was mathematical expectation, not machine failure (expected TNO count ~0.1 at any plausible density). The decisive fact: every exposure download already contains all 62 CCDs (bulk.fits.fz ~2GiB) — full-CCD extraction uses one and discards 98.4% of the sky coverage already paid for. Correct hunting ground = full mosaic (2.8 deg²/exposure, 60x area for zero added download cost). Constraint: naive scan cost also scales ~60x (35min/night → ~36h) so mosaic scanning requires scan-throughput engineering first (vector-grid reduction, kernel optimization, or selective multi-CCD extraction as an intermediate step).

## Lesson 34: mosaic-scale campaigns are disk-shaped, not compute-shaped

The naive mosaic expansion (62 chips x 40 frames x 28 MB) needs ~70 GB per
night — impossible on campaign hardware. What actually works: restrict to the
chips inside a radius of the target (~0.45 deg keeps ~12 central chips),
scan each chip series independently, and delete raw cutouts plus the residual
cube the moment a chip's scan finishes, keeping only scan products. Archive
data is reproducible; scan outputs are not. Peak disk drops from impossible
to ~5 GB per night. Design rule for archival mining: storage architecture
decides feasibility before sensitivity does.

Operational companions, bought with real failures: concurrent download
shards must never share a tmp file name (pid/shard-suffixed); orphan tmp
cleanup must use a staleness guard or it deletes live downloads of sibling
shards; pkill patterns that appear in your own shell's command line kill
the invoking shell — use pidfiles for service restart logic.

## Lesson 35 — field selection: ecliptic latitude first (2026-12-26)

A moving-object survey designed to avoid crowded planes is an asteroid desert.
DES supernova fields sit at ecliptic latitude -45 deg; SkyBoT census at C1 found
zero catalogued objects within 0.5 deg, so a zero-result there can never be
validated against positive controls. Selection rule, in order: (1) |beta|<20 deg,
preferably <10; (2) dense same-night sequencing; (3) stacked depth; (4) positive
control density; (5) access cost. Census of the DECam archive along the ecliptic
found a compact dense-drilling footprint at (207.9, -11.5), beta=0.0 deg:
2021-07-21/22 consecutive nights, 70-90 exposures/night across g/r/i, with 186
catalogued objects within 0.5 deg. Registry and census method live in
docs/data-sources.md.

## Lesson 36 — frame-preservation logic must be tested against real triage formats (2026-12-28)

The scan driver's keep-frames-on-UNKNOWN logic silently failed for weeks: the
triage-results.json is a bare list, but the shell inline python called
`tr.get(...)` on it, raising AttributeError, which the except branch mapped to
keep=0 — frames were ALWAYS deleted, even for chips with unknown hits, making
the mandated visual inspection impossible. Two rules: (1) shell-embedded python
with try/except-pass is a bug amplifier — test the exception paths; (2) after
scanning, verify preservation actually happened before relying on it.

## Lesson 37 — saturated-star bleed trails ring as fast vertical movers (2026-12-28)

X1 z-band scan UNKNOWN hits are dominated by another artifact class: bleed
trails (charge overflow columns) from saturated stars. They are vertical in
detector coordinates in every frame, so the scan rings them preferentially at
high vertical velocities (vy ~1500-2000 px/day) — a telltale systematic:
real asteroid populations never share one velocity direction. Fast veto test
on raw frames: count pixels > sky+400 in the hit column versus columns ±40px
away; bleed columns score >1.8x in every frame. Hits at high |vy| sitting on
such columns are artifacts — N13/N16/N22 confirmed 6/6 frames each. Passing
hits (no bleed) still require the full visual gate. The static-source mask
does not catch these because the bleed is narrow and offset from the parent
star's core.

## Round-6 ZTF confirmation final verdict (2026-12-30)

492 of the 610 round-5 single-epoch candidates were put through full ZTF
confirmation scans. Result: 490 inconsistent, 2 unreadable artifacts,
ZERO consistent. The round-5 TESS candidate population is comprehensively
falsified — no real moving objects among them. The remaining 118 candidates
were drawn from the same noise distribution and cannot change the verdict.
This line is closed. Incidental lesson: bulk-deletion of re-downloadable
pixel data must verify what small json artifacts live inside the same
directories — the round-5 scan metrics were lost with the pixel bulk, though
the confirmation outcomes survived elsewhere and the verdict is unaffected.
