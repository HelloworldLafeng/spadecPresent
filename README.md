# Qwen2.5-VL ViSpec Multimodal Demo

这是一个专用于现场展示的精简仓库。它选取 1～2 个 ScienceQA 图像样本，使用 `Qwen2.5-VL-7B-Instruct` 直观展示：

- 图片、问题与选项的多模态输入；
- Baseline、Medusa、Ours 三种解码方式的文本输出；
- 精确到两位小数的 tokens/s 与相对加速比。

仓库不包含训练、数据生成、全量评测、其他数据集或其他基础模型实现。

## 展示效果

程序先在 Linux 终端显示图片、问题和选项，再依次运行三种方法：

```text
+----------+------------------+---------+---------+
| Method   | Speed (tokens/s) | Speedup | Result  |
+----------+------------------+---------+---------+
| Baseline |            10.00 |   1.00x |         |
| Medusa   |            14.00 |   1.40x |         |
| Ours     |            20.00 |   2.00x | FASTEST |
+----------+------------------+---------+---------+
```

图片优先由 `chafa` 渲染；没有 `chafa` 时自动使用 Pillow 生成 ANSI 彩色字符图。原始 PNG 同时保存到结果目录。

## 环境

- Linux + NVIDIA GPU；
- Python 3.10 或更新版本；
- 建议预留至少 30 GiB 磁盘空间；
- 先安装与服务器 CUDA 匹配的 PyTorch，再执行：

```bash
pip install -r requirements.txt
```

## 第一步：一键下载全部公开资产

```bash
bash download_demo_assets.sh
```

默认写入 `/data/vispec`：

```text
/data/vispec/
├── models/
│   ├── base/
│   │   └── Qwen2.5-VL-7B-Instruct/
│   ├── medusa/
│   │   └── Qwen2.5-VL-7B-Instruct/
│   └── ours/
│       └── ViSpec-Qwen2.5-VL-7B-Instruct/
└── bench_data/
    └── huggingface_cache/
```

下载内容：

| 用途 | Hugging Face 仓库 |
|---|---|
| 基础模型 | [`Qwen/Qwen2.5-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) |
| Medusa | [`ping69852/Medusa-Qwen2.5-VL-7B-Instruct`](https://huggingface.co/ping69852/Medusa-Qwen2.5-VL-7B-Instruct) |
| Ours | [`JLKang/ViSpec-Qwen2.5-VL-7B-Instruct`](https://huggingface.co/JLKang/ViSpec-Qwen2.5-VL-7B-Instruct) |
| 数据集 | [`derek-thomas/ScienceQA`](https://huggingface.co/datasets/derek-thomas/ScienceQA) |

脚本优先使用 `https://hf-mirror.com`，失败时回退 Hugging Face 官方站。修改存放位置：

```bash
ASSET_ROOT=/your/data/disk/vispec bash download_demo_assets.sh
```

社区 Medusa checkpoint 被锁定到 commit `41b99cce57e1e5f3d573ad6f280460cf1dacd671`，并校验 2.33 GB 权重文件的 SHA-256。加载时使用 `weights_only=True`。

## 第二步：运行快速展示

展示两张图片：

```bash
python run_qwen_demo.py \
  --asset-root /data/vispec \
  --samples 2 \
  --overwrite
```

只展示一张图片：

```bash
python run_qwen_demo.py \
  --asset-root /data/vispec \
  --samples 1 \
  --overwrite
```

默认每种方法 warm-up 1 次，每张图片最多生成 256 tokens。`--samples` 只能是 `1` 或 `2`，不会误跑完整数据集。

## 输出

默认写入 `qwen_demo_results/`：

```text
qwen_demo_results/
├── input_images/
├── raw/
├── logs/
├── summary.md
├── summary.csv
└── summary.json
```

`run_speed_benchmark.py` 是展示入口使用的内部执行器，通常无需直接调用。

## Dry run

只检查最终命令，不加载模型：

```bash
python run_qwen_demo.py --asset-root /data/vispec --samples 2 --dry-run
```

## 来源与许可

本仓库基于 [ViSpec 官方实现](https://github.com/KangJialiang/ViSpec) 精简，仅保留 Qwen 现场展示所需部分。项目遵循 [Apache License 2.0](LICENSE)。
