# SX4 第 32 步 LoRA 适配器

adapter_model.safetensors 和 adapter_config.json 是训练完成的增量权重与配置。基座为 [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a)，请按原仓库许可取得。此处不重复分发基座。96 个张量共 7,864,320 个参数，秩 16，alpha 32，dropout 0.05。

## 本地推理

参考环境为 Windows、Python 3.13 x64、NVIDIA RTX 4060 Laptop、支持 CUDA 12.8 的驱动。使用 NF4 双重量化和 FP16。先预留基座下载空间。在仓库根目录用 PowerShell 执行。

    py -3.13 -m venv .venv
    .\.venv\Scripts\python -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
    .\.venv\Scripts\python -m pip install -r model/requirements.txt
    .\.venv\Scripts\python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-4B',revision='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a',local_dir='base')"
    .\.venv\Scripts\python -B model/infer.py base "计算 7 加 8。"

已有基座时可直接用基座目录替换 base。程序依次输出原版和 SX4 答案，并校验全部 96 个张量。示例关闭思考，回答上限 128 个 token，仅用于检查加载和切换。显存不足时关闭其他占用 GPU 的程序后重试。张量校验失败时检查基座修订号与 PEFT 版本。

## 训练和评测

训练使用独立的 Colab Linux T4 环境。选择空闲 T4 和已安装 CUDA PyTorch 的全新运行时，将原样的 pilot.py 放到 /content，再执行 !python /content/pilot.py。脚本使用 Linux 文件锁，检查 GPU 和已有归档，自动安装 transformers 5.6.2、peft 0.19.1、bitsandbytes >= 0.48 和 accelerate >= 1.10。它从内嵌压缩数据还原 train.json 并校验摘要，随机种子 301，AdamW，学习率 2e-5，预热 3 步，余弦调度。输出 /content/SX4_pilot_032.zip。不同软硬件的结果可能存在差异。

training.json 记录损失。commit.json 的 signature 依次对应训练数据摘要、基座修订号和训练脚本摘要，其中独立的 sha256 字段对应原始优化器状态 state.pt，推理无需此文件。selection.json 记录开发集选择结果。正式评测使用相同题目、相同提示、贪心解码、4096 个思考 token 和 512 个回答 token 的上限。verify.py 调用 score500.py 的解析与数值比较函数，从现有回答复核得分，无需重新生成。
