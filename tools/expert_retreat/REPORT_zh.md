# handle_basket 脚本专家撤手改动：张开后停顿 → 竖直抬高 → 再后退（2026-10-30，3090）

背景：初赛官方成绩 handle_basket 11/100，本地 98%。10-29 复盘（`初赛官方结果复盘与决赛策略_2026-10-28.md` 第 6 节）已查明差异在主办方机器上 DexSim 的接触结果：放下牛奶后，张开的左夹爪在撤手时沿篮沿高度横向离开，在他们的机器上把牛奶连篮子一起带起。本次改动让专家（以及用它采集的数据训练的 π0.5）放下牛奶后的撤手不依赖接触细节。

## 0. 结论速览

| 项目 | 结果 |
|---|---|
| 改动 | 左夹爪完全张开后**原地停顿 12 步**，再沿世界 z **竖直抬高 8 cm**（15 步），再后退到原来的 monitor 位姿（24 步）；右臂搬篮子的动作不变，只是整体后移 27 步 |
| 专家总步数 | 335 → **362**（官方上限 500；成功判定在第 352–361 步触发） |
| 官方 100 seed、官方代码路径上的专家成功率 | 基线（原专家）**98/100**，成功回合平均 329.0 步；改动后 **98/100**，成功回合平均 355.8 步 （两组各 2 个失败都不是撤手造成的：篮子倾斜生成后自行滑动、或贴篮沿放置时的接触随机性；同 seed 重复 3 次两组各 8/9，见第 2 节） |
| 撤手阶段篮子位移（136–187 步，100 回合） | 改动后水平位移中位数 0.0000 m、最大 0.0085 m（最大值是 ep13 第 135 步牛奶弹出时篮子被顶起后回落，不是撤手碰到篮子）；基线在它自己的撤手窗口 137–161 步最大 0.0038 m |
| 开环回放（官方 ep0/1/3/4/5，π0.5 评测框架） | **5/5 成功**，平均 355.6 步；136–187 步篮子水平位移全部 0.0000 m，竖直 ≤ 0.0003 m；官方动作同样开环回放时 ep1、ep5 失败 |
| 采集 profile | `config/randomization/handle_basket/off_a_retreat/`（官方初赛 random 范围原样）+ 已替换的 `upstream/configs/handle_basket/action_config.json`；2 回合采集 smoke 通过（2/2 保存，每回合 362 帧） |

## 1. 改动内容

### 1.1 专家在哪里
handle_basket 的脚本专家由两部分组成：`robosynchallenge/tasks/handle_basket/action_bank.py` 只是一组通用的节点/边函数（`plan_trajectory`、`stand_still`、`execute_open/close`、IK 位姿生成），**动作序列本身写在 `configs/handle_basket/action_config.json`**：`node` 定义关键位姿（由物体位姿经偏移/旋转 + IK 得到），`edge` 定义各执行器（left_arm / right_arm / left_eef / right_eef）按顺序执行的轨迹段及步数，`sync` 定义跨执行器依赖，EmbodiChain 的 `ActionBank.gantt()` 用 OR-Tools 求最短排程，`create_action_list()` 填充动作。所以本次改动只改 JSON，`action_bank.py` 不动（`upstream/` 与官方 bundle 的两份文件本来就逐字节相同）。

### 1.2 改了什么（语义 diff 见 `action_config.retreat.semantic.diff`，共 138 行）
- 新增节点 `left_arm_milk_retreat_up_qpos`：`left_arm_milk_place_pose` 沿世界 z（extrinsic）+0.08 m → IK（种子 `left_arm_milk_place_qpos`，含 `is_qpos_flip` 检查）。
- 左臂边 `left_move_basket_to_monitor`（24 步，place → monitor）替换为三段：
  1. `left_place_hold`：`stand_still` 在 `left_arm_milk_place_qpos`，**12 步**；
  2. `left_place_to_retreat_up`：`plan_trajectory` place → retreat_up，**15 步**；
  3. `left_retreat_up_to_monitor`：`plan_trajectory` retreat_up → monitor，24 步。
- `sync`：`left_place_hold` 依赖 `open1`（夹爪完全张开后才开始计时）；`right_init_to_pre1` 改为依赖 `left_retreat_up_to_monitor`（右臂仍等左臂撤完再动）。
- monitor 位姿（xy=(0.5,0.25)、俯仰 −20°、高度同 place）**保持不变**——曾试过把 monitor 也抬高 8 cm，官方 ep1 上 IK 不可达，故放弃；从抬高点到 monitor 的关节插值在横向离开的同时缓慢下降 8 cm，离开篮子区域时仍在原路径之上。
- 其余节点、边、右臂全部不变。生成脚本：`official_replay/expert_retreat/make_action_config_retreat.py --hold 12 --lift 0.08 --lift-duration 15 --monitor-from place`。

### 1.3 时间表（1 起编号的动作步，取自导出的专家动作；100 个 seed 排程完全相同）

| 阶段 | 基线 | 改动后 |
|---|---|---|
| 左臂：init→pre1→grasp，闭爪，抬起，移到篮上方，下放 3 cm | 1–124 | 1–124（相同，动作逐步差 < 1e-4 rad） |
| 左夹爪 open1（0→1 线性） | 126–135 | 126–135 |
| **停顿（夹爪全开、左臂静止）** | — | **136–148** |
| **竖直抬高 8 cm** | — | **149–163** |
| 后退到 monitor | 137–160 | 164–187 |
| 右臂：init→pre1→grasp，闭爪，抬篮，左移放下，开爪 | 161–294 | 188–321 |
| ending（右臂静止 40 步） | 295–335 | 322–362 |

## 2. 验证 A：官方 100 个 seed 上的专家成功率（3090）

设置：公开 RoboSynChallenge 77ce57bd + 证据包的官方 `random/gym_config.json` + EmbodiChain 89c14da8（主办方提交），评测器为 10-29 的 `ROBOSYN_SEED_LIST` 补丁版 `scripts/eval_policy.py`（专家预检关、`eval_reset_sync_steps 0`、三机位视频、每回合 500 步上限），与 10-29 复现 π0.5 时完全相同的代码路径。专家通过一个"策略适配器" `policy/expert_hb`（`official_replay/expert_retreat/policy/expert_hb/__init__.py`）接入评测器：每回合 reset 后在评测器自己的场景上调用 `create_demo_action_list` 规划，然后逐步执行，计划用完后保持最后一个动作直到成功判定或超时；同时导出每步 1×14 动作和每步篮子/牛奶位置。基线用原 `action_config.json`（树 RSC6），改动后用新 JSON（树 RSC8），两个树除该文件外相同。

| 组 | 树 / GPU | 成功 | 成功回合平均步数（min–max） | 失败回合（1 起编号，官方 seed 顺序） | 专家规划长度 |
|---|---|---|---|---|---|
| 基线（原专家） | RSC6 / GPU0，`out/base100_g0` | **98/100** | 329.0（325–333） | 62、99 | 100 回合全部 335 |
| 改动后（停顿+抬高+后退） | RSC8 / GPU2，`out/retreat100_g2` | **98/100** | 355.8（352–361） | 13、99 | 100 回合全部 362 |

两组各失败 2 回合（运行时间 2026-10-30 05:34–06:19 北京时间，每组约 42 分钟），**都与撤手无关**：
- **ep13（seed 659730044，仅改动后失败）**：两组到第 135 步的动作逐步相同（最大差 1.4e-6 rad），牛奶放置点离篮心 7.7 cm、搁在篮沿上；基线这次运行里牛奶在 132–135 步顺着篮沿滑入篮内，改动后这次运行里第 135 步（夹爪刚全开、停顿尚未开始）牛奶被弹出篮外、篮子瞬间被顶起 2.2 cm。同一 seed 各重复 3 次（`out/ep12_base_r*`、`out/ep12_retreat_r*`）：基线 3/3、改动后 3/3 成功。这是接触求解的运行间差异，发生在停顿/抬高之前（`montage/fail_RSC8_ep012_cam{0,1}.png`）。
- **ep62（seed 1241219158，仅基线失败）与 ep99（seed 480807417，两组都失败）**：第 1 步两组场景完全相同（100 回合篮子/牛奶位置差 ≤ 0.1 mm），但这两个场景里篮子以倾斜姿态生成（官方配置 `init_basket_pose` 绕 y 轴 0–15°），落台后前 100 步内自行滑动 2–6 cm、一度抬起最多 9 cm，而专家在第 0 步就按滑动前的篮子位姿规划了全部动作，于是牛奶放到篮外（ep62 基线：第 110 步牛奶离篮心 14.9 cm）或右臂抓不到篮子（ep99 改动后：牛奶放入篮内，第 300 步篮子仍在原地未被搬动）。滑动量每次运行不同（ep62：基线 6.5 cm / 改动后 1.9 cm；ep99：5.1 / 5.2 cm），同一 seed 时成时败：重复 3 次（`out/failrep_*`），ep62 基线 3/3、改动后 3/3；ep99 基线 2/3、改动后 2/3。100 回合里篮子滑动 >3 mm 的只有 ep53、ep62、ep99 三个场景，失败全部落在其中（ep53 滑 4 mm，两组都成功）。
- **ep99 基线那次失败正是官方失败模式**：第 135 步牛奶仍卡在全开的指间（离篮心 10 cm、高 11 cm），第 137 步起横向撤手时把篮子带起 2.6 cm、牛奶甩出（`montage/fail_RSC6_ep098_cam1.png` 第 141 步）；同一 seed 改动后的那次运行牛奶在张开时落入篮内、撤手窗口篮子零位移，之后败在右臂抓篮（篮子滑动所致）。因为篮子滑动量两次不同，这不是严格受控对比，但说明官方失败模式在我们这里也偶发，而新撤手在该场景上避开了它。

合计（百回合 + 重复）：基线 98/100 + 8/9，改动后 98/100 + 8/9，没有回归。

撤手窗口内篮子是否被碰动（每步篮子位置由适配器记录）：

| 组 | 窗口 | 篮子水平位移 中位数 / 最大 | >1 mm 的回合数 | 竖直位移最大 |
|---|---|---|---|---|
| 基线 | 137–161（它的后退段） | 0.0000 / 0.0038 m | 1（ep99：撤手时篮子被带起 2.6 cm，即官方失败模式） | 0.0257 m |
| 改动后 | 136–187（停顿+抬高+后退） | 0.0000 / 0.0085 m | 2（最大 8.5 mm 为 ep13，其余 <5 mm） | 0.0175 m |

说明：在我们的 3090 上基线的撤手本来就不碰篮子（这正是 10-29 的结论：同样的动作在主办方机器上才出问题），所以这项检查只能证明新撤手在我们这里同样干净、且没有引入新的碰撞；改动的价值在几何上——横向离开前已先竖直抬高 8 cm，并给了牛奶 12 步落定时间。

## 3. 验证 B：改动后专家动作在 π0.5 评测框架里开环回放（官方 ep0、ep1、ep3、ep4、ep5）

把改动后专家在这 5 个官方场景上的动作序列导出（每步 1×14，362 步，之后用最后一步补齐到 500 步，避免 π0.5 接管），写成 `official_replay/openloop_actions_retreat_ep0_1_3_4_5.json`（键 "0".."4"），用 10-29 的 `ROBOSYN_OPENLOOP_ACTIONS` 补丁（树 RSC5，π0.5 F7-40k 正常加载，但送入 `env.step` 的动作被录制动作替换）在官方 EmbodiChain 上回放；本次给该补丁加了每步篮子/牛奶位置记录（`ROBOSYN_OPENLOOP_STATES`，`eval_policy_openloop3.py`）。

| 回合位置 | 官方回合 | seed | 结果 / 步数 | 136–187 步篮子最大水平位移 | 同窗口竖直位移 | 第 187 步牛奶-篮子水平距 / 高差 | 官方动作开环回放（10-29） |
|---|---|---|---|---|---|---|---|
| 0 | ep0 | 1342032286 | 成功 / 356 | 0.0000 m | 0.0000 m | 0.024 / +0.032 m | 成功 |
| 1 | ep1 | 1614835352 | 成功 / 355 | 0.0000 m | 0.0000 m | 0.063 / +0.047 m | **失败** |
| 2 | ep3 | 981223013 | 成功 / 354 | 0.0000 m | 0.0002 m | 0.074 / +0.044 m | 成功 |
| 3 | ep4 | 851860251 | 成功 / 356 | 0.0000 m | 0.0000 m | 0.062 / +0.045 m | 成功 |
| 4 | ep5 | 720204360 | 成功 / 357 | 0.0000 m | 0.0003 m | 0.072 / +0.046 m | **失败** |

5/5 成功，平均 355.6 步（`out/openloop_retreat2_g3`，第一次未带位置记录的回放 `out/openloop_retreat_g3` 同样 5/5、平均 355.0 步）。日志里 π0.5 对同一观测给出的动作与录制的专家动作只差约 0.01–0.03 rad（它本来就是在这类专家数据上训练的）。

## 4. 撤手阶段逐帧对比图

`montage/final_ep000_cam1.png`、`final_ep003_cam1.png`（左腕相机）与 `final_ep000_cam0.png`、`final_ep003_cam0.png`（cam_high）。四行同一 seed、同一时间轴（第 125、135、141、148、155、163、170、180、187、200 步）：
- A 官方录制动作在 3090 上开环回放（10-29，RSC4）；B 基线专家（RSC6 百回合跑）；C 改动后专家（RSC8 百回合跑）；D 改动后专家动作在 π0.5 框架里开环回放（RSC5）。
- 读图：A、B 在第 141 步时张开的夹爪已横向移出，篮沿掠过手指（左腕相机里篮子只剩边缘）；C、D 在 141–148 步夹爪仍张开停在篮子正上方，牛奶已落定在指间下方，155–163 步篮子在画面中"竖直远去"（抬高），170 步之后才横向离开。cam_high 里 C、D 第 155/163 步左臂明显高于 A、B。
- `montage/retreat_fail_ep012_cam{0,1}.png`：第 2 节讨论的唯一失败回合，第 124–135 步牛奶搁在篮沿上、第 135 步被弹出篮外，发生在停顿开始之前。

## 5. 采集 profile 与采集命令

已在 3090 `/workspace/RoboSynVLA` 上落地：
- `upstream/configs/handle_basket/action_config.json` ← 改动后版本（sha256 前缀 29e2232cbc7b）；原文件备份为 `upstream/configs/handle_basket/action_config.pre_retreat_2026-10-30.json`（与官方 bundle 的 `action_config.json` 逐字节相同）。overlay 里 `configs/handle_basket/action_config.json` 是指向它的符号链接，所以 handle_basket 的**所有** profile（clear/random/off_a/rs_* …）此后都用新专家采集；要用旧专家就把备份拷回去。
- `config/randomization/handle_basket/off_a_retreat/gym_config.json`：官方初赛 random 配置原样（与 `off_a` 内容相同、与 `official_replay/bundle_data/configs/handle_basket/random/gym_config.json` 相等），`manifest.json` 记录用途。随机范围不小于官方范围（就是官方范围）。

采集命令（数据落在 `data/synth/handle_basket/off_a_retreat/`，清单在 `runs/manifests/collect/handle_basket/off_a_retreat/`，都在 /data；不要像 10-05 那样把 overlay/synth 根指到 /mnt/db）：

```bash
cd /workspace/RoboSynVLA
ROBOSYN_COLLECT_GPU=0 bash scripts/collect.sh handle_basket off_a_retreat 2_1 --max_episodes 100 --headless
```

多卡并行时每张卡各起一份（`ROBOSYN_COLLECT_GPU=1 …`，数据目录会自动编号 `cobotmagic_sim_handle_basket_00N`）；要和 10-05 的 rs_* 批次一样走 `collect_matrix.sh` 也可以：`bash scripts/collect_matrix.sh handle_basket 100 off_a_retreat 0 2_1`。`2_1` 表示采完顺带转成 LeRobot 2.1（原 3.0 版保留为 `*_v3.0`）；只要 3.0 就写 `3_0`。`run_env` 只保存专家成功的回合，每回合 362 帧。

采集 smoke（GPU4，独立 overlay/synth 根 `data/overlay/robosyn_smoke`、`data/synth_smoke`，不污染正式数据）：`ROBOSYN_COLLECT_RUN_ID=smoke_off_a_retreat_20261030 … collect.sh handle_basket off_a_retreat 3_0 --max_episodes 2 --headless` → 2/2 回合保存（第 2 回合用了 2 次尝试），数据 `data/synth_smoke/handle_basket/off_a_retreat/cobotmagic_sim_handle_basket_000`（724 帧），`run_manifest.json` status=succeeded，270 s。读 parquet 核对：两回合都是左夹爪第 136 帧全开、左臂第 137–149 帧静止、第 150 帧起抬高、右臂第 189 帧起动——与评测导出一致。

## 6. 注意事项与局限

1. **我们的仿真复现不了主办方机器上的接触结果**（10-29 结论），所以这里无法直接演示"新撤手在他们机器上不再带起篮子"；能给出的证据是：几何上横向离开前已竖直抬高 8 cm 且牛奶有 12 步落定时间、官方 100 seed 上无回归、开环回放篮子零位移。
2. 官方 100 seed 上两组各 2 个失败来自篮子倾斜生成后自行滑动（专家按第 0 步、滑动前的位姿规划）或放置点贴篮沿时的接触随机性，与撤手无关；"规划前让场景先落定"或"右臂抓篮前按当前篮子位姿重规划"是另一个可做的改进，本次未动。
3. π0.5 学"停顿"：12 步静止动作在 50 步的动作块里是常见片段，但若模型在该状态上犹豫，可能把停顿拉长；评测时注意平均步数（专家 ~355，上限 500 仍有余量）。
4. `eval_expert_check: true` 的本地评测（`scripts/eval.sh`，非官方 seed 列表）此后用新专家做可行性过滤，候选 seed 的取舍可能与旧 run 不完全一致（本次 100 个官方 seed 上新节点 IK 全部可达，预计差别很小）。
5. `scripts/sync_upstream.sh` 只会 stash pi05 的那个补丁，同步上游会覆盖 `action_config.json`——同步后需重新从备份/`official_replay/expert_retreat/action_config.retreat.json` 拷回或重跑 `make_action_config_retreat.py`。
6. RSC5 的 `scripts/eval_policy.py` 现在是 `eval_policy_openloop3.py`（openloop2 + 位置记录，超集，默认行为不变）。

## 7. 文件索引（3090）

- `official_replay/expert_retreat/`：`make_action_config_retreat.py`、`action_config.orig.json`、`action_config.retreat.json`、`action_config.retreat.semantic.diff`、`policy/expert_hb/`（适配器 + deploy yml）、`run_expert_seeds.sh <tag> <gpu> <tree> [EmbodiChain] [seed_list]`、`summarize_run.py`、`run_states_report.py`、`openloop_states_report.py`、`retreat_montage.py`、`montage/*.png`。
- 运行目录（未删除、未覆盖任何旧目录）：`official_replay/out/{base100_g0,retreat100_g2,openloop_retreat_g3,openloop_retreat2_g3,smoke_*,ep12_*}`（info/eval.log/expert_actions.json(+.meta/.states)）；视频与 `evaluation_metrics.json` 在 `RSC6|RSC8/eval_result/handle_basket/expert_hb/random/None/expert/<时间戳>/`、`RSC5/eval_result/handle_basket/robosyn_team/random/None/robosyn_team/2026-10-30_05-43-09/`。RSC6/RSC7/RSC8 是 10-30 从 RSC2 克隆的树（RSC7 用于 smoke 与单 seed 重复）。
- 本地（Mac）镜像：`官方证据分析_2026-10-28/专家撤手改动_2026-10-30/`（本文、montage、diff、两版 action_config、tools）。
