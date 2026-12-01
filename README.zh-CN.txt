RLVR 课堂实验  Windows NVIDIA 离线版

英文主版见 README.txt。本文件与英文版的章节顺序一致。

运行环境
  使用 Windows 10 或 11 x64、带 6 GB 显存的 NVIDIA CUDA 显卡和兼容的 NVIDIA 驱动。
  CUDA 12.6 随附的 Windows 驱动版本为 560.76。请使用适合本机显卡的当前驱动。
  包内包含 Python 3.11、CUDA 12.6 版 PyTorch 2.7.1、C++ 运行库、模型权重和数据集。
  解压到本地短路径，例如 D:\ML\RLVR。在解压目录内打开 Git Bash，运行下方命令。
  这些脚本调用包内的 Windows Python。

开始
  bash ./03_Compare.sh  打开本地对话页，体验已训练的课堂示例 LoRA。
  bash ./00_Smoke.sh    用本机显卡对书中例题采样 4 条回答，显示奖励、对数概率和解码速度。
  bash ./01_Train.sh    补全下方的学生任务后开始训练。结果保存到 run-rlvr。
  bash ./02_Test.sh     在 16 道留出题上评估训练前后的策略。
  训练后再次运行 bash ./03_Compare.sh，选择“My trained LoRA”（自己的 LoRA）。
  开始训练前，在对话页的启动终端按 Ctrl+C 结束服务并释放显存。

学生任务
  用记事本或代码编辑器打开 rlvr_lab.py，搜索 RL ALGORITHM TODO。
  在 rl_objective(rewards, completion_logps) 中实现第 6 章的组内相对优势和序列级
  策略梯度损失。两个输入都是同一道题的一维张量。返回交给优化器最小化的可微标量。
  检查混合奖励组的优势符号，以及同分组的零学习信号。训练循环会跳过同分组的
  优化器更新。脚手架已提供采样、验算、优化器和训练前后评估。

数据与判分
  data/train.jsonl  32 道训练题，包括书中解为 83 的方程。
  data/test.jsonl   16 道独立留出题，方程和整数解均与训练集互不重叠。
  每行包含 id、question、answer。模型输入为题目。验证器提取最后一个 \boxed{...}，
  框内整数与参考答案一致时得 1 分，其余情况得 0 分。

训练与对话
  实验冻结 FP16 主模型，只更新秩为 8 的 LoRA 适配器。最多处理 32 组，每组并行采样
  4 条回答，每条最多生成 160 个新词元。训练循环约 24 分钟停止领取新任务。
  训练进程的 29 分钟硬上限包含加载与保存。评估单独运行。
  训练产生 metrics.csv、training.json 和 adapter 目录。评估产生 evaluation.csv。
  课堂示例用相同数据和训练目标在 CPU FP32 下训练。记录见
  example-adapter/training_summary.json。
  对话页共享一份主模型，在训练后的一栏启用 LoRA。两栏各自保留最近 4 轮对话，
  同轮使用相同的用户问题和解码设置。包内题目的回答会显示验证器得分。

耗时估算
  RTX 3050 或 RTX 4050 这一级别的 6 GB 卡预计训练约 5–10 分钟。
  课堂示例实际进行了 4,417 个批量解码轮次。假设每秒 12–25 轮，采样约需 3–6 分钟，
  模型加载、优化器更新和权重保存会另占时间。显卡型号和功耗设置会影响实际用时。
  可以用 4,417 除以 00_Smoke.sh 显示的 rounds/s，粗估本机采样耗时的秒数。
  课堂示例在 CPU FP32 上实测约 20.5 分钟。上述 GPU 用时为估算。

提交
  提交补全的目标函数、metrics.csv、training.json 和 evaluation.csv。报告优化器更新
  次数、训练耗时、峰值显存，以及训练前后答对和可解析方框答案的题数。选一个混合
  奖励组或同分组，解释它提供的学习信号。

来源
  Sebastian Raschka《从零构建推理模型》MEAP 第 7 版 §6.7–6.16 和附录 E.6。
  https://github.com/rasbt/reasoning-from-scratch/tree/main/ch06/02_rlvr_grpo_scripts_intro
  Qwen3-0.6B 模型卡与 Apache 2.0 许可证。https://huggingface.co/Qwen/Qwen3-0.6B
  NVIDIA CUDA 12.6 驱动与运行库发行说明。
  https://docs.nvidia.com/cuda/archive/12.6.0/cuda-toolkit-release-notes/index.html
