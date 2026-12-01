<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="zh/banner-dark.svg">
    <img alt="OneJev，多模态 System One 决策模型" src="zh/banner.svg" width="100%">
  </picture>
</p>

<p align="center"><a href="https://github.com/OmniJev/OneJev">English</a> · <b>简体中文</b> · <a href="README_zh-Hant.md">繁體中文</a> · <a href="README_ja.md">日本語</a> · <a href="README_ko.md">한국어</a> · <a href="README_th.md">ภาษาไทย</a> · <a href="README_tr.md">Türkçe</a></p>

<p align="center">
  <a href="https://huggingface.co/collections/OmniJev/onejev16"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging_Face-OneJev1.6-FFD21E?style=flat-square&logo=huggingface&logoColor=black"></a>
  <a href="https://modelscope.ai/organization/OmniJev"><img alt="ModelScope" src="https://img.shields.io/badge/ModelScope-OneJev1.6-624AFF?style=flat-square&logo=modelscope&logoColor=white"></a>
  <a href="https://huggingface.co/spaces/BradNLP/OneJev"><img alt="Demo" src="https://img.shields.io/badge/Demo-Try_it-F83800?style=flat-square&logo=gradio&logoColor=white"></a>
  <a href="https://github.com/OmniJev/OneJev"><img alt="GitHub" src="https://img.shields.io/badge/GitHub-OmniJev%2FOneJev-181717?style=flat-square&logo=github&logoColor=white"></a>
  <a href="https://omnijev.github.io/OneJev/"><img alt="Website" src="https://img.shields.io/badge/Website-OneJev-0A84FF?style=flat-square&logo=googlechrome&logoColor=white"></a>
</p>
<p align="center">
  <a href="https://huggingface.co/datasets/OmniJev/OneJev-Data"><img alt="Data" src="https://img.shields.io/badge/Data-OneJev--Data-FF9D00?style=flat-square&logo=huggingface&logoColor=white"></a>
  <a href="../LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache_2.0-D22128?style=flat-square&logo=apache&logoColor=white"></a>
  <a href="https://github.com/OmniJev/Flide"><img alt="Flide" src="https://img.shields.io/badge/Engine-Flide-00A890?style=flat-square&logo=data:image/svg%2bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjIgMS41IDE3IDE3IiBzaGFwZS1yZW5kZXJpbmc9ImNyaXNwRWRnZXMiPjxwYXRoIGZpbGw9IiMzQTg2RkYiIGQ9Ik0yIDhoN3YxaC03ek0yIDloN3YxaC03ek0yIDEwaDd2MWgtN3pNMiAxMWg3djFoLTd6Ii8+PHBhdGggZmlsbD0iI0VGNDc2RiIgZD0iTTEyIDNoNHYxaC00ek0xNyAzaDJ2MWgtMnpNMTEgNGg1djFoLTV6TTE3IDRoMnYxaC0yek0xMCA1aDJ2MWgtMnpNMTAgNmgydjFoLTJ6TTkgN2gydjFoLTJ6TTkgOGgydjFoLTJ6Ii8+PHBhdGggZmlsbD0iI0YyOEUyQiIgZD0iTTkgOWg3djFoLTd6TTE3IDloMnYxaC0yek05IDEwaDd2MWgtN3pNMTcgMTBoMnYxaC0yeiIvPjxwYXRoIGZpbGw9IiMwMEE4OTAiIGQ9Ik05IDExaDJ2MWgtMnpNOSAxMmgydjFoLTJ6TTEwIDEzaDJ2MWgtMnpNMTAgMTRoMnYxaC0yek0xMSAxNWg1djFoLTV6TTE3IDE1aDJ2MWgtMnpNMTIgMTZoNHYxaC00ek0xNyAxNmgydjFoLTJ6Ii8+PC9zdmc+Cg=="></a>
  <a href="https://pytorch.org"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white"></a>
  <a href="https://github.com/huggingface/transformers"><img alt="Transformers" src="https://img.shields.io/badge/Transformers-5%2B-FFD21E?style=flat-square&logo=huggingface&logoColor=black"></a>
</p>

OneJev 是基于 [Qwen](https://huggingface.co/Qwen) 的多模态 System One 决策模型，一次前向传播即可为截图、照片、视频和文本上的带类型问题返回校准后的概率，提供 0.8B、4B、9B 和 27B 四种尺寸。

## 🔥 新闻

- 🔥 **2026-11-26** 我们发布了基于 Gemma 4 31B 的 [OneJev 1.7g-31B](https://huggingface.co/collections/OmniJev/onejev17)，并提供 llama.cpp 用的 GGUF 文件，欢迎试用。
- **2026-10-17** 我们在 [Hugging Face](https://huggingface.co/collections/OmniJev/onejev16) 和 [ModelScope](https://modelscope.ai/organization/OmniJev) 发布了 OneJev 1.6，欢迎试用。
- **2026-10-13** 我们发布了 [OneJev 1.5](https://huggingface.co/collections/OmniJev/onejev15)，欢迎试用。
- **2026-09-28** 我们上线了在线 demo，👉 [点我试用](https://huggingface.co/spaces/BradNLP/OneJev)。
- **2026-09-27** 我们发布了 [OneJev](https://huggingface.co/collections/OmniJev/onejev) 和 [OneJev 数据集](https://huggingface.co/datasets/OmniJev/OneJev-Data)。

## Decision Index（公开部分）

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="zh/progress-dark.svg">
    <img alt="像素柱状图，Decision Index 0.3 公开部分得分，OneJev 1.6 对比 OneJev 1.5：0.8B 48.82 对 42.71（+6.1），4B 62.01 对 54.89（+7.1），9B 65.31 对 59.03（+6.3），27B 69.49 对 63.64（+5.8）" src="zh/progress.svg" width="100%">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="zh/leaderboard-dark.svg">
    <img alt="按模型尺寸分的四张 Decision Index 0.3 公开部分排行榜，各列前十，OneJev1.6 高亮：OneJev1.6-0.8B 在 51 个 2.5B 参数以下的模型中排第 1，OneJev1.6-4B 在 38 个 3B 到 6B 的模型中排第 1，OneJev1.6-9B 在 26 个 6B 到 12B 的模型中排第 1，OneJev1.6-27B 在 59 个 25B 到 36B 的模型中排第 2" src="zh/leaderboard.svg" width="100%">
  </picture>
</p>

## 其他评测

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="zh/results-dark.svg">
    <img alt="像素柱状图：四个尺寸的 OneJev1.6 与 Jev 1.13、Jev-Omni 12B、Qwen3.8-27B 思考模式在 OneJev 测试集、DecisionBench 困难、TypeSafe 和 MMStar 上的对比" src="zh/results.svg" width="100%">
  </picture>
</p>

准确率（%）。OneJev 测试集是我们自己的留出集，其余为公开评测。

## 速度

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="zh/speed-dark.svg">
    <img alt="一块 H200、一张 1280x720 截图的延迟：0.8B 1 个问题 31 ms，10 个问题 51 ms，每个问题 5.1 ms；4B 1 个问题 64 ms，10 个问题 104 ms，每个问题 10.4 ms；9B 1 个问题 81 ms，10 个问题 131 ms，每个问题 13.1 ms；27B 1 个问题 189 ms，10 个问题 324 ms，每个问题 32.4 ms" src="zh/speed.svg" width="100%">
  </picture>
</p>

## 快速开始

任选一种后端启动，再运行下面的 Python 示例。

### 选项 A：Flide

适用于 NVIDIA GPU，支持文本、图片和视频。[Flide](https://github.com/OmniJev/Flide) 是我们的决策模型推理引擎。

```bash
uv venv -p 3.12 && source .venv/bin/activate
uv pip install flide torchvision
flide serve --model OmniJev/OneJev1.6-0.8B --port 8000
```

### 选项 B：llama.cpp

使用 GGUF 模型，支持文本和图片；视频使用 Flide。先安装 [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/install.md)（macOS 可运行 `brew install llama.cpp`）。

```bash
pip install git+https://github.com/OmniJev/OneJev.git
qev serve --gguf mradermacher/OneJev1.6-0.8B-GGUF:Q8_0 --port 8000
```

### 选项 C：Docker

适用于 NVIDIA GPU，主机只需装好驱动。[Flide 镜像](https://hub.docker.com/r/omnijev/flide)首次启动时会把模型下载到你的 Hugging Face 缓存。

```bash
mkdir -p ~/.cache/huggingface
docker run --gpus all -p 8000:8000 \
  --user $(id -u):$(id -g) \
  -v ~/.cache/huggingface:/data/hf \
  omnijev/flide serve --model OmniJev/OneJev1.6-0.8B
```

NVIDIA 驱动较旧时用 `cu126` 标签。AMD GPU 和 Apptainer 的用法见 [Flide 安装文档](https://docs.flide.org/install/#docker)。

### 发起请求

服务地址是 `http://localhost:8000`。在另一个终端中，用你自己的 `screenshot.png` 运行示例：

```bash
IMG=$(base64 -w0 screenshot.png)
curl http://localhost:8000/v1/systemone -H "Content-Type: application/json" -d @- <<EOF
{
  "state": {"任务": "支付 ACME 的待付款发票", "屏幕": "<image:1>"},
  "media": [{"type": "image", "data": "data:image/png;base64,$IMG"}],
  "questions": {
    "完成状态": {"type": "noul", "instructions": "发票已付款"},
    "下一步": {"type": "choice", "instructions": "智能体下一步应该做什么？",
              "criteria": {"点击": "点击界面元素", "输入": "输入文字", "滚动": "滚动页面", "停止": "停止操作"}},
    "任务进度": {"type": "score", "instructions": "任务完成到哪一步了？",
                "criteria": ["尚未开始", "完成一半", "即将完成", "已完成"]}
  }
}
EOF
```

`answers.完成状态.noul` 是“是”的概率，`answers.下一步.probabilities` 给出每个选项的概率，`answers.任务进度.score` 是期望等级。

接口兼容 TypeSafe System One。更多示例：[视频](../examples/video.py)、[curl](../examples/curl.sh)、[官方 TypeSafe SDK](../examples/official_sdk.py)。

## 训练

```bash
git clone https://github.com/OmniJev/OneJev.git
cd OneJev
pip install -e ".[train]"

# A、B 二选一，下面默认启用 A。
# A. Demo：100 条样本，含图片（23 MB）
hf download OmniJev/OneJev-Data sample/sample-100.parquet --repo-type dataset --local-dir data/onejev
python -m train.unpack data/onejev --sample

# B. 全量数据：94,707 条（17.7 GB）。使用 B 时，取消下面两行的注释，并跳过 A。
# hf download OmniJev/OneJev-Data --repo-type dataset --include "data/*.parquet" --local-dir data/onejev
# python -m train.unpack data/onejev
```

两种方式都会生成 `data/onejev/train.jsonl`，并将图片和视频帧解包到 `data/onejev/media/`。

[OneJev-Data](https://huggingface.co/datasets/OmniJev/OneJev-Data) 公开了原始 99,193 道训练题中的 94,707 道，其余来源不允许再分发。

### 微调

四个模型分别基于 Qwen3.5-0.8B、Qwen3.5-4B、Qwen3.5-9B 和 Qwen3.8-27B，冻结视觉塔，微调一轮。配置使用 `5e-6` 学习率、16,384 token 长度上限，对答案概率计算交叉熵和 Brier 损失。在四张 GPU 上训练 4B 模型：

```bash
torchrun --nproc-per-node 4 -m train.sft --config train/configs/onejev_4b_full.yaml
```

配置：[0.8B](../train/configs/onejev_08b_full.yaml) · [4B](../train/configs/onejev_4b_full.yaml) · [9B](../train/configs/onejev_9b_full.yaml) · [27B](../train/configs/onejev_27b_full.yaml)。将 `--nproc-per-node` 设为 GPU 数量；9B 和 27B 配置启用 FSDP，分片存储模型与优化器状态。使用自有数据时，修改配置中的 `train` 和 `media_root`。

4B 的最终模型保存在 `train/runs/onejev_4b/final`，可直接启动：

```bash
flide serve --model train/runs/onejev_4b/final --format onejev --port 8000
```

## Friendly Links

- [LINUX DO](https://linux.do)
- [Jev](https://typesafe.ai)
- [Awesome JEV](https://github.com/OmniJev/awesome-jev-gallery)
- [Awesome JEV Website](https://omnijev.github.io/awesome-jev-gallery/)
- [PlayJev](https://github.com/OmniJev/PlayJev)

## 许可证

[Apache 2.0](../LICENSE)

## 星标与下载量

<p>
  <a href="https://star-history.com/#OmniJev/OneJev&Date"><img src="https://api.star-history.com/svg?repos=OmniJev/OneJev&type=Date" alt="OneJev 在 GitHub 上的星标" width="49%"></a>
  <a href="https://huggingface.co/OmniJev"><img src="downloads.svg" alt="OneJev 在 Hugging Face 上的下载量" width="49%"></a>
</p>

## 引用

```bibtex
@misc{onejev2026,
  title        = {{OneJev}: A Multimodal System One Decision Model},
  author       = {{OmniJev Team}},
  year         = {2026},
  howpublished = {\url{https://github.com/OmniJev/OneJev}}
}
```
