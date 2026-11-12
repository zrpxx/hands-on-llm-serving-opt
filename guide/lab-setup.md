# 实验环境

验证原理、写代码，一台普通笔记本的 CPU 就够了；要做性能实验，才需要 GPU。这一页先说清楚什么样的硬件能做哪些内容，再讲怎么安装、怎么确认环境没问题。

## 1. 什么硬件能做什么

| 硬件 | 例子 | 能做的内容 | 建议 |
|---|---|---|---|
| 只有 CPU | 任意笔记本，8 GB 以上内存 | 全部交互组件，各部分的估算和模拟脚本；[项目 1](stage1/project-miniserve.md) 到[项目 4](stage4/project-cluster-commander.md) 的开发和单元测试，[项目 2](stage2/project-quant-arena.md) 的小模型对比实验，项目 4 和[毕业项目](final/graduation.md)的模拟与规划 | 平时读教程、写代码用它就行 |
| 一张 24 GB 的卡 | RTX 4090、RTX 3090、A10、L4 | 第 0、1 部分的 GPU 实验（Qwen3-0.6B 或量化后的 8B），项目 1 的性能实验，项目 2 的真实模型实验 | 在云平台上按小时租 |
| 一张 48～80 GB 的卡 | L40S、A100、A800、H100 | BF16 的 Qwen3-8B、14B 高并发压测，[项目 3](stage3/project-kernel-forge.md) 的算子测速（开发和测试用 CPU 上的 Triton 解释器就能做） | 想要完整的压测曲线时，租几个小时 |
| 多张卡 | 2 张 A100，8 张 H200 等 | 实测第 4 部分的 TP、PP 和 PD 分离，以及项目 4 末尾选做的 GPU 验证 | 只有想实测第 4 部分时才用得上；项目 4 本身是模拟器，不需要 GPU |

顺带说一下 FP8。Ada（RTX 4090、L40S、L4，计算能力 8.9）、Hopper（H100、H200、H20，9.0）和 Blackwell 这几代支持 FP8 计算；Ampere（A100、A800 是 8.0，RTX 3090、A10 是 8.6）不支持。在 Ampere 的卡上用 FP8 的 KV Cache 或权重，省下的只有显存和带宽，计算之前还得转回 BF16（[0.5 节](stage0/05-gpu-specs.md)）。

## 2. 安装

建议用 [uv](https://docs.astral.sh/uv/) 或 conda 单独建一个 Python 3.11 或 3.12 的环境：

```bash
uv venv --python 3.11
source .venv/bin/activate

# 基础依赖，以及项目 1 的测试依赖
uv pip install torch transformers safetensors tokenizers fastapi uvicorn httpx pytest

# 有 NVIDIA GPU 时
uv pip install vllm              # 第 0 部分起的对照引擎
uv pip install "sglang[all]"     # 1.4、1.5 节的对比实验
uv pip install lm-eval           # 第 2 部分的精度评测
```

Triton 一般会跟着 PyTorch 一起装好，第 3 部分要用。

## 3. 下载模型

最常用的是这两个模型：

- **Qwen/Qwen3-0.6B**：权重约 1.2 GB。第一次跑通流程，或者在小显存的卡上调试，用它正合适。
- **Qwen/Qwen3-8B**：权重约 16.4 GB。想看到真实的显存瓶颈和并发曲线，就得用它。

在国内直连 Hugging Face 比较慢，可以走镜像，或者用魔搭：

<!-- tabs:start -->
#### **Hugging Face 镜像**
```bash
export HF_ENDPOINT=https://hf-mirror.com
hf download Qwen/Qwen3-0.6B --local-dir ./models/Qwen3-0.6B
# 旧版的 huggingface_hub 用的命令是 huggingface-cli download
```
#### **魔搭 ModelScope**
```bash
uv pip install modelscope
modelscope download --model Qwen/Qwen3-0.6B --local_dir ./models/Qwen3-0.6B
```
<!-- tabs:end -->

vLLM 也能直接从魔搭加载模型，设置环境变量 `VLLM_USE_MODELSCOPE=True` 即可。

## 4. 验证环境

### 4.1 CPU

这一步不用下载任何模型：

```bash
# 显存估算
python code/stage0/estimate_memory.py code/stage0/configs/qwen3-8b.json --gpu-mem 80 --max-len 4096

# 生成一个随机权重的小模型，再跑项目 1 参考实现的测试
python code/project1/tools/make_tiny_model.py --out /tmp/tiny --layers 4 --hidden 128
MINISERVE_IMPL=solution pytest -q code/project1/tests
```

测试全部通过，CPU 这边的环境就没问题了。

### 4.2 GPU

```bash
vllm serve Qwen/Qwen3-0.6B --max-model-len 4096 --port 8000
```

再开一个终端：

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "用一句话解释什么是 KV Cache"}],
    "max_tokens": 64
  }'
```

能收到一段 JSON 格式的回答，环境就齐了。接下来从 [0.1 模型服务概览](stage0/01-serving-landscape.md) 读起。
