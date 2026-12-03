# ApexBoomerang (`氖氖氖`)

「回旋镖大作战 · 1v1」（`dartfu-v3`）单文件 C++17 强化学习 Bot。当前开源的是排位赛线上出战版 **v5**（`v_2a8d77b231b9`，内部模型架构代号为 `v6`，因此源码文件名与命名空间带有 `_v6` 后缀），包含与线上逐字节一致的推理单文件、C++ 观测编码与向量环境、PyTorch QAT-PPO 训练和量化导出脚本，以及对应的 FP32 权重。

- 排位赛 Bot 主页：<https://arena.meowllm.top/rank/boomerang/bot.html#b_ed273f63aec7>
- 网页真人挑战：<https://arena.meowllm.top/ep11/play.html#opp=rank:v_2a8d77b231b9>
- GitHub Release（`v5.0.0`）：<https://github.com/bzhxycx/apex-boomerang/releases/tag/v5.0.0>
- 线上成绩（截至 2026-12-03 22:41）：总榜 `#13 / 310`，评分 `+603.6 ±29`（95% 区间 `574.2–632.9`），累计 `1,026` 局（现役计分 `836` 局，`432` 胜 `2` 平 `402` 负），Linux 单核耗时 `p99 = 0.2 ms`、`max = 0.3 ms`，0 故障
- `bot/player.cpp` 与线上运行版本逐字节一致（LF 换行）：`256,987` Unicode 码点（上限 `262,144`）、`651,325` 字节（上限 `1,048,576`），SHA-256 为 `77b867413106e8b7cf8c399823187a7209c40384b62811be4a1c4fd6f04ec792`

## 目录结构

```text
.
├── bot/
│   └── player.cpp                 # 与线上 v5 逐字节一致的单文件 C++17 推理代码
├── cpp/
│   ├── obs_encoder_v6.hpp         # 288 维自中心物理特征编码、0 延迟侧信道与动作解码
│   ├── net_infer_v6.hpp           # 15-bit BMP Unicode 权重解包与 SSE2 前向推理
│   ├── opp_tactical_rusher.hpp    # 原创近战突脸/反格挡陪练假人
│   └── dart_vec_env_v6.cpp        # 多线程 C++17 向量环境与公开回放转 BC 管线
├── python/
│   ├── model_v6.py                # 2-ResBlock 256 宽 QAT Actor-Critic 网络
│   ├── export_cpp_v6.py           # 行级对称 int8 量化与 15-bit BMP Unicode 打包
│   ├── build_dist_v6.py           # 单文件合并器（可直接逐字节复现 bot/player.cpp）
│   ├── train_bc_v6.py             # 行为克隆冷启动训练脚本
│   ├── train_ppo_v6.py            # GPU QAT-PPO + PFSP League 训练脚本
│   ├── gen_mit_opps.py            # 从官方 MIT 仓库生成本地陪练头文件
│   ├── test_vec_env_v6.py         # VecEnv 吞吐与数值自测
│   └── test_quant_parity_v6.py    # PyTorch QAT-int8 与 C++ SSE2 推理一致性校验
├── weights/
│   ├── ppo_900m_v5.pt             # 线上 v5 对应的 FP32 权重
│   └── bc_v6_best.pt              # 行为克隆冷启动 FP32 权重
├── requirements.txt
└── LICENSE
```

## 核心设计

### 1. 288 维自中心特征与 0 延迟侧信道（`cpp/obs_encoder_v6.hpp`）

所有空间量都投影到以己方指向对手为 x 轴的局部坐标系下：

- **DELAY=4 精确物理前向投影**：由于对手观测有 4 帧延迟，编码器在每帧用 `dart::move_body` 与飞镖步进公式把可见或最后已知的对手与敌镖前推至当前时刻，并外推未来 8 帧敌镖轨迹段。
- **0 延迟侧信道**：己方飞镖状态没有延迟。当己方飞行中的飞镖在非墙体附近突变为 `D_GROUND` 时，当帧区分对手触发了格挡还是发生了拼镖，避免苦等 4 帧延迟。
- **局部几何与战术特征**：包含 1–6 帧飞镖碰撞与闪避/格挡可行性、连续方向墙体与深坑射线、8 方向精确走位安全性、5×5 局部自中心地形网格、塌陷相位安全中心以及 4 帧敌我与飞镖历史。
- **因子化动作空间**：`MOVE(17)`（静止 + 16 方向）、`ACT(6)`（`NONE / THROW / MELEE / DASH / RECALL / A_BLOCK`）、`AIM(25)`（`0` 为自动瞄准，`1..16` 为 `-22.5°..+22.5°` 每 `3°` 一档，`17..24` 覆盖 `±37.5°..±82.5°` 宽角）、`DASH(17)`。

### 2. 轻量残差网络、QAT-int8 量化与 SSE2 推理（`python/model_v6.py`、`cpp/net_infer_v6.hpp`）

- 主干为 `288 -> 256 -> 256 -> 256` 的 2 个残差块（LayerNorm + SiLU），后接 4 个策略头和 1 个价值头，训练阶段全程开启行级对称 int8 伪量化（QAT）。
- 导出时将量化后的 int8 权重按每字符 15 bit 打包进 BMP Unicode 区间 `U+3400..U+B3FF`（共 `188,149` 个权重字符 + `9,020` 个 FP32 缩放/偏置字符）。
- 第 0 步将权重解包至连续内存（线上体检 `first_ms = 6.77 ms`，`peak_rss = 2.4 MB`），后续每步用 SSE2 乘加完成一次单前向，Linux 单核 `p99 = 0.2 ms`、`max = 0.3 ms`。

### 3. 轻量确定性护盾（`python/build_dist_v6.py` `--safe-tactics`）

线上版本不做树搜索，仅在网络输出外包了一层低开销的确定性检查：

1. **冲刺落坑否决**：精确模拟 `dash_pre + dash_t + dash_post` 轨迹；若会落坑，依次尝试 `±6° / ±12°` 偏转，仍不安全则回退至走位或投掷。
2. **塌陷召回与走位落坑否决**：召回结束前脚下即将塌陷时中断召回；走位 2 步内会落坑时，按 `move_logits` 从高到低回退至安全方向，必要时用安全冲刺脱困。
3. **3 步来镖致死救险**：当网络未主动选 `A_BLOCK` 且未来 3 步会被飞行敌镖命中时，按“安全走位 → 格挡 `A_BLOCK` → 安全冲刺”的顺序补救。

### 4. 训练流程与吞吐优化（`python/train_bc_v6.py`、`python/train_ppo_v6.py`）

硬件环境为单张 RTX 3070 Laptop（8 GB 显存）和 Ryzen 7 5800H（16 线程）：

- **行为克隆冷启动**：从官方公开回放接口拉取 1,318 局高分胜局，用 `env_convert_replays_to_bc` 逐帧重演生成 `263,440` 条转移样本训练冷启动模型 `weights/bc_v6_best.pt`。
- **两阶段 QAT-PPO（`0 -> 450M -> 900M` 步）**：采用自博弈 + PFSP League 历史快照 + 脚本陪练池（含原创近战突脸假人 `TacticalRusher`）。
- **吞吐优化**：Stage 2 中途移除了会拖慢同步屏障的重搜索陪练，并在训练脚本中开启 `allow_tf32`、`bf16` 自动混合精度与 `AdamW(fused=True)`，消除内层 `.item()` 同步气泡并合并 Rollout 的 D2H 拷贝，扩展至 `2048` 并发环境后，吞吐从约 `39k sps` 提升至约 `88k–93k sps`。

## 复现与验证

先安装 Python 依赖（需匹配本机 CUDA 版本的 PyTorch）：

```bash
pip install -r requirements.txt
```

### 1. 逐字节复现线上 `bot/player.cpp`

```bash
python python/build_dist_v6.py weights/ppo_900m_v5.pt --out build/repro_player.cpp --safe-tactics
```

输出的 `build/repro_player.cpp` 与仓库中的 `bot/player.cpp` 及线上 `v5` 逐字节一致（SHA-256 为 `77b867413106e8b7cf8c399823187a7209c40384b62811be4a1c4fd6f04ec792`）。

### 2. 校验 PyTorch QAT-int8 与 C++ 推理一致性

```bash
python python/test_quant_parity_v6.py weights/ppo_900m_v5.pt
```

### 3. 本地编译并运行对局 / 训练

从官方开源仓库 <https://github.com/chen-006/meow-ai-arena>（MIT）或排位赛选手包获取 `dart.hpp` 与 `maps/*.txt`（放到 `./rank-kit/`）：

```bash
# 编译单文件 Bot
g++ -std=c++17 -O2 -I rank-kit bot/player.cpp -o build/player.exe

# 独立编译 C++17 向量环境（仅依赖官方 dart.hpp 与内置 TacticalRusher）
g++ -std=c++17 -O3 -shared -I rank-kit -I cpp cpp/dart_vec_env_v6.cpp -o build/dart_vec_env_v6.dll

# 如需加入官方 AI 与 community/boomerang MIT 陪练，可先运行：
# python python/gen_mit_opps.py --arena-repo /path/to/meow-ai-arena
# g++ -std=c++17 -O3 -shared -DAPEX_WITH_MIT_OPPS -I rank-kit -I cpp -I build/opps cpp/dart_vec_env_v6.cpp -o build/dart_vec_env_v6.dll

# 自测向量环境与启动 QAT-PPO 训练
python python/test_vec_env_v6.py
python python/train_ppo_v6.py --bc weights/bc_v6_best.pt --resume weights/ppo_900m_v5.pt --out-dir runs/rl_v6 --total-steps 450000000 --qat
```

## 已知不足

- 对高频突脸型对手时，空手静止 `RECALL` 偶尔会被冲刺取消踢击打断；近距离被护盾触发 `A_BLOCK` 后，6 帧后摇也可能被对手冲刺捡镖反杀。
- 当前模型规模约 20 万参数，单步只用掉了约 2% 的 CPU 预算（`0.2 ms / 10 ms`），尚未引入镜像等变增容、局内时序记忆或局部前瞻搜索。

## 开源协议与致谢

- 本仓库全部原创代码与权重采用 **MIT License** 开源。
- 裁判引擎、物理规则头文件 `dart.hpp` 与地图来自官方开源仓库 [chen-006/meow-ai-arena](https://github.com/chen-006/meow-ai-arena)（MIT）。
- 行为克隆冷启动使用了平台公开回放接口的对局数据；离线训练陪练阶段使用了官方 AI、`community/boomerang`（MIT）社区开源 Bot，以及早期平台公开过源码的部分玩家版本（仅作本地离线陪练，本仓库不二次分发任何第三方源码或回放数据）。
