# DataRSI

本阶段交付可迁移的单卡运行环境、BIRD-SQL 数据准备和局部执行结果评分。已接通 Pi Agent 的四题答案引导采集与清洗。无提示推理、失败诊断与纠正、迭代 SFT 和正式检查点轮换尚未实现。环境检查不会启动正式实验。开发约束见 [AGENTS.md](AGENTS.md)。

## 启动

宿主机需要 Linux x86_64、Docker Engine、Compose、Bash、curl、flock 和 sha256sum。实卡检查还需要兼容 CUDA 12.9 的 NVIDIA 驱动和 NVIDIA Container Toolkit。推理、训练和 Node 依赖均在镜像内。当前服务器使用项目目录 /home/zqj/datarsi。

准备好 [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) 的完整本地目录后，在仓库根目录运行以下命令。已准备好 models/Qwen3.5-9B 时可省略 MODEL_ROOT。

```bash
MODEL_ROOT=/absolute/path/to/Qwen3.5-9B ./datarsi setup
```

setup 在镜像不存在时构建，随后执行离线检查，下载并展开开发集和训练集，最后用 CPU 验证真实权重。重复运行会复用现有文件。若调整 Dockerfile 或依赖锁，显式执行 `./datarsi build`。模型文件夹必须包含配置、tokenizer 和所有权重文件，不能有指向挂载外的链接。默认脚本会尝试从宿主 HF 缓存中的固定快照建立只读模型目录，同一文件系统使用硬链接，不要原地修改。快照为 `c202236235762e1c871ad0ccb60c8ee5ba337b9a`。

| 入口 | 行为 |
|---|---|
| `./datarsi build` | 从锁定摘要的 vLLM 和 Node 基础镜像构建 datarsi:0.1-cu129 |
| `./datarsi check` | CPU 检查 Pi、vLLM、微型随机 Qwen3.5 的 BF16 LoRA 反向传播、保存重载、BIRD 单测、TypeScript 严格类型检查和 Pi 集成测试 |
| `./datarsi prepare dev train` | 下载缺失压缩包、校验、解包并验证任务和数据库，已展开目录只做验证 |
| `./datarsi model-check` | CPU 加载真实 9B 语言权重，挂接临时 LoRA 并做四个 token 的前向检查 |
| `./datarsi gpu-check` | 在唯一允许的 GPU 上验证微型 BF16 LoRA，不运行 9B 训练 |
| `./datarsi smoke` | 临时启动 vLLM，对 9B 发送一条合成请求，退出服务 |
| `./datarsi smoke-lora` | 从真实权重创建未训练的 rank 4 临时适配器，通过 vLLM 的 student 接口请求一次，容器退出后销毁临时文件 |
| `./datarsi pilot` | 串行执行四道固定训练题，记录采集、评分及逐消息清洗耗时 |
| `./datarsi serve` | 前台运行 vLLM，监听容器内 127.0.0.1:8000，无宿主端口映射 |

GPU 启动入口在当前服务器固定检查 nvidia-smi 索引 3，按 UUID 暴露单卡。发现计算进程、明显负载或本项目锁被占用即退出，禁止换卡。容器内该卡编号为 cuda:0。迁移至其他服务器时可显式指定 DATARSI_GPU_INDEX。预检不能替代集群资源预留。服务检查使用 4096 上下文、单并发和 eager 模式，仅供兼容性验证。无检查点时模型名为 base，存在 checkpoints/latest 时同时加载 student 适配器。当前入口按最大 rank 64 配置。

## 镜像

- 系统 python3 用于 vLLM 0.29.0。/opt/train/bin/python 用于 Transformers 5.16.1、PEFT 0.20.0 和 Accelerate 1.14.0。训练虚拟环境继承不可变基础镜像的 PyTorch 2.13.0+cu129 和 Transformers，PEFT 仅装在训练环境中。
- Node 22.23.5 和 Pi SDK 1.10.0 按 docker/package-lock.json 安装。依赖位于 /opt/node_modules。源码挂载到 /opt/datarsi 下，镜像不包含项目源码、数据或密钥。
- 构建需要联网。Compose 运行时禁用外网。CPU 容器限制为两核、40 GiB 内存，真实权重检查需要足够的宿主内存。
- 迁移时可在原服务器执行 `docker save datarsi:0.1-cu129 | gzip -1 > datarsi-image.tar.gz`，目标机执行 `docker load -i datarsi-image.tar.gz`。单独同步 Git 仓库、模型目录、data/bird/train 和 data/bird/dev。需要续训时附带 checkpoints/latest 及其实际目标目录。目标机执行 `./datarsi setup`。离线复用已展开数据无需原始 zip。

## 数据与评分

采用 [BIRD 官方 train/dev](https://bird-bench.github.io/) SQLite 版本。下载脚本支持断点续传，校验值来自本次固定的上游文件，见 [SHA256SUMS](benchmarks/bird/SHA256SUMS)。更换版本时使用独立数据目录，勿混用。解包仅保存题面、标注及 SQLite 文件，保留下载包。请为原始包、嵌套包及展开数据预留足够磁盘。

- data/bird/{train,dev}/tasks.jsonl 仅含 id、db_id、question 和 evidence。训练集 ID 使用题目行号，开发集使用官方 question_id，均带 split 前缀。
- gold.json 存放独立的标准 SQL 映射。db/ 为数据库。不要将整个数据目录暴露给 Agent，工具只允许访问当前任务数据库。CPU 准备容器是受信任的数据处理端。
- [本地 EX 函数](benchmarks/bird/evaluate.py) 参考[官方实现](https://github.com/AlibabaResearch/DAMO-ConvAI/blob/main/bird/llm/src/evaluation.py)比较行集合，忽略行顺序和重复，使用只读连接。增加了 SQLite 指令回调超时和返回行数上限，不能等同于官方排行榜结果。生产评测仍需独立受限的执行进程和硬超时。
- 检查文件存在、数据库可读和模型兼容性不代表完成了基准测试。

## BIRD 四题计时

`./datarsi pilot` 运行固定四道训练题，启动当前基础模型，完成后释放服务。使用 Pi 会话、真实只读 SQLite 工具、运行时关键词检查和逐消息语义清洗，不训练。检查 GPU 规则与其他入口相同。样本输出在 outputs/ 时间目录中。严禁将试跑记录直接作为合格轨迹或 SFT 数据。通过独立评分程序核验工具执行与最终答复，仍需单独审查清洗质量。

### 一键回归结果

2026-12-15 使用 GPU 3 和 Qwen3.5-9B BF16 单并发回归。vLLM 冷启动 113 秒，表中时间单位为秒，合计包括采集、判分和清洗，未计入服务启动与退出。采集已包含关键词提取及 SQLite 调用。

| BIRD 训练题 | 采集 | 清洗 | 合计 |
|---|---:|---:|---:|
| 1 | 15.70 | 7.86 | 23.75 |
| 6100 | 17.73 | 10.13 | 27.93 |
| 3100 | 18.37 | 12.65 | 31.09 |
| 500 | 22.08 | 11.92 | 34.12 |

平均每题 29.22 秒。四题的工具查询和最终提交分别通过本地 EX，清洗后提交内容不变，12 对真实工具调用和返回均保留。提交须为独立 SQL 或单个 SQL 代码块，工具查询成功不能代替最终提交。此次没有实际触发拦截。检查统计文件中的 `checksPassed`，该字段要求工具查询和最终提交均正确、最终文本保留且未命中显式泄漏标记。运行成功或未命中标记均不能排除隐性泄漏。答案引导结果不能用作无提示基准成绩。

`./datarsi check` 在隔离的 CPU 容器中使用脚本模拟模型响应，配合真实 Pi SDK 和临时 SQLite，覆盖同轮关键词隔离、拦截后继续执行、任务重置、提示恢复、严格配对与前缀清洗。实卡入口单独运行。

### 初次分阶段计时记录

2026-12-15，A6000 单卡、BF16、vLLM eager、上下文上限 12288、并发 1。首次服务启动至健康检查约 113 秒。下表为秒，执行列包含关键词提取和工具调用。复测只读取保存的原始轨迹，按时间顺序清洗每条 Assistant。合计为两阶段相加，不包含启动、单独评分、失败重试及人工调试。

| BIRD 训练题 | 执行 | 最终清洗复测 | 相加 |
|---|---:|---:|---:|
| 1 | 14.73 | 7.51 | 22.24 |
| 6100 | 约 18.59 | 9.84 | 28.43 |
| 3100 | 16.94 | 11.02 | 27.96 |
| 500 | 22.76 | 11.39 | 34.15 |

6100 的首次计时在清洗失败前未落盘，执行时间由上一题统计文件和本题原始轨迹的修改时间估算。最初清洗中有两题触发输出长度上限，后续统一按非空字段约束输出复测。每题 4 个 Assistant 回合、3 次实际工具调用，未触发拦截。最后一次工具 SQL 的行集合全部符合参考结果。最终文本均未按要求提交 SQL，故严格提交通过数为零。3100 复测仍命中参考信息标记。该样本仅用于估算短任务耗时。
