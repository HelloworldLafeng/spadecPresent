# Qwen 展示资产说明

## 模型

本演示固定使用 `Qwen2.5-VL-7B-Instruct`，三种方法共享同一个基础模型：

| 方法 | 权重 |
|---|---|
| Baseline | `Qwen/Qwen2.5-VL-7B-Instruct` 标准自回归解码 |
| Medusa | `ping69852/Medusa-Qwen2.5-VL-7B-Instruct` |
| Ours | `JLKang/ViSpec-Qwen2.5-VL-7B-Instruct` |

运行 `bash download_demo_assets.sh` 后，模型位于：

```text
/data/vispec/models/base/Qwen2.5-VL-7B-Instruct/
/data/vispec/models/medusa/Qwen2.5-VL-7B-Instruct/
/data/vispec/models/ours/ViSpec-Qwen2.5-VL-7B-Instruct/
```

社区 Medusa 权重包含 3 个 heads，并使用 `pytorch_model_fsdp.bin`。项目会自动识别 head 数量、验证固定 SHA-256，并使用 `weights_only=True` 加载。

## 数据

演示只使用 [`derek-thomas/ScienceQA`](https://huggingface.co/datasets/derek-thomas/ScienceQA)。它包含图片、科学问题和选项；evaluator 会过滤无图片样本，并要求模型生成答案与解释。

数据缓存位置：

```text
/data/vispec/bench_data/huggingface_cache/datasets/
```

仓库保留必要元数据：

```text
src/data/scienceqa/
├── problems.json
├── pid_splits.json
└── captions.json
```

## 终端图片

1. 有 `chafa` 时优先使用；
2. 没有时使用 Pillow 的 ANSI True Color 字符渲染；
3. 非交互输出中保存 PNG 并打印路径。

## 最短运行命令

```bash
bash download_demo_assets.sh

python run_qwen_demo.py \
  --asset-root /data/vispec \
  --samples 2 \
  --overwrite
```
