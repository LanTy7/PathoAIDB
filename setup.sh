#!/usr/bin/env bash
# ============================================================================
# Qwen3.8-27B-FP8 微调环境一键部署脚本 (Linux / 超算)
#
# 作用: 在超算登录节点上创建 conda 环境 qwen (Python 3.12) 并安装
#       ms-swift 微调全套依赖, 最后自动运行环境自检。
#
# 用法:
#   bash setup.sh
#
# 可选环境变量:
#   CONDA_ENV_NAME=qwen     conda 环境名 (默认 qwen)
#   TORCH_INDEX=...         PyTorch 下载源, 默认 cu124 (与 requirements 锁定的
#                           torch 2.6.0 匹配):
#                           https://download.pytorch.org/whl/cu124
#                           驱动较新也可用: https://download.pytorch.org/whl/cu126
#   USE_MIRROR=1            pip 使用清华镜像 (超算网络慢时使用)
#   SKIP_FLASH_ATTN=1       跳过 flash-attn 编译 (可选组件, 默认尝试安装;
#                           编译约 20-60 分钟, 训练可用 sdpa 注意力替代)
#   WITH_VLLM=1             额外安装 vllm (训练不需要, 仅推理/RL 用)
#
# 若编译 flash-attn / causal-conv1d 报错找不到 nvcc, 先执行:
#   module load cuda/12.8   (版本号按超算实际提供的修改)
# 然后重新运行本脚本 (已装部分会自动跳过)。
# ============================================================================
set -euo pipefail

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
info() { echo -e "${GREEN}[INFO]${NC} $1"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
die()  { echo -e "${RED}[ERROR]${NC} $1"; exit 1; }

ENV_NAME="${CONDA_ENV_NAME:-qwen}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --------------------------------------------------------------------------
# 0. 定位 conda (优先 PATH, 其次常见安装路径)
# --------------------------------------------------------------------------
if ! command -v conda >/dev/null 2>&1; then
    for c in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" \
             "$HOME/miniconda3/bin" /opt/conda /opt/miniconda3 /opt/anaconda3; do
        if [ -x "$c/bin/conda" ]; then export PATH="$c/bin:$PATH"; break; fi
    done
fi
command -v conda >/dev/null 2>&1 \
    || die "未找到 conda。请先加载超算的 conda 模块 (例如: module load anaconda3) 或安装 Miniforge 后重试"

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

# --------------------------------------------------------------------------
# 1. 创建并激活环境 (Python 3.12)
# --------------------------------------------------------------------------
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    warn "conda 环境 '$ENV_NAME' 已存在, 跳过创建 (如需完全重建: conda env remove -n $ENV_NAME)"
else
    info "创建 conda 环境: $ENV_NAME (Python 3.12) ..."
    conda create -n "$ENV_NAME" python=3.12 -y
fi

conda activate "$ENV_NAME"
PYV="$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
[ "$PYV" = "3.12" ] || die "当前 Python 为 $PYV, 必须是 3.12 (flash-linear-attention 硬性要求)"
info "已激活环境: $ENV_NAME (Python $PYV)"

# --------------------------------------------------------------------------
# 2. pip 镜像 (可选)
# --------------------------------------------------------------------------
if [ "${USE_MIRROR:-0}" = "1" ]; then
    info "配置 pip 清华镜像 ..."
    pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
fi

# --------------------------------------------------------------------------
# 3. 安装 PyTorch (CUDA 版本按超算驱动选择 TORCH_INDEX)
# --------------------------------------------------------------------------
info "安装 PyTorch (下载源: $TORCH_INDEX) ..."
info "若下载慢/失败, 可 Ctrl+C 后改用: TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash setup.sh"
pip install --upgrade torch torchvision --index-url "$TORCH_INDEX"

# --------------------------------------------------------------------------
# 4. 安装核心依赖 (ms-swift / transformers v5 / deepspeed 等)
# --------------------------------------------------------------------------
info "安装 requirements.txt ..."
pip install -r "$SCRIPT_DIR/requirements.txt"

# --------------------------------------------------------------------------
# 5. 编译安装需要 --no-build-isolation 的依赖
# --------------------------------------------------------------------------
HAVE_NVCC=0
command -v nvcc >/dev/null 2>&1 && HAVE_NVCC=1

# 编译目标 GPU 架构: 有卡则自动探测, 无卡(登录节点常见)默认 H100/H800 (SM 9.0)
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    CCAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d ' ')"
    [ -n "$CCAP" ] && export TORCH_CUDA_ARCH_LIST="$CCAP"
else
    export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
    warn "未检测到 GPU, 编译架构默认按 SM 9.0 (H100/H800)。若是 A100 请先: export TORCH_CUDA_ARCH_LIST=8.0"
fi
export MAX_JOBS="${MAX_JOBS:-$(nproc)}"
[ "$MAX_JOBS" -gt 32 ] && MAX_JOBS=32 && export MAX_JOBS   # 防止并行过大撑爆内存

# 5.1 flash-linear-attention (必须, Qwen3.8 线性注意力层)
info "安装 flash-linear-attention (必须) ..."
pip install --upgrade "flash-linear-attention>=0.4.2" --no-build-isolation

# 5.2 causal-conv1d (推荐; 失败可继续, 会回退到 PyTorch 原生实现, 稍慢)
if [ "$HAVE_NVCC" = "1" ]; then
    info "安装 causal-conv1d (推荐) ..."
    pip install --upgrade causal-conv1d --no-build-isolation \
        || warn "causal-conv1d 安装失败, 已跳过 (不影响训练, 卷积层用原生实现, 略慢)"
else
    warn "未找到 nvcc, 跳过 causal-conv1d。如需安装: module load cuda 后执行 pip install --upgrade causal-conv1d --no-build-isolation"
fi

# 5.3 flash-attn (可选; 编译最耗时, 可用 sdpa 替代)
if [ "${SKIP_FLASH_ATTN:-0}" != "1" ]; then
    if [ "$HAVE_NVCC" = "1" ]; then
        info "编译安装 flash-attn 2.8.3 (约 20-60 分钟, 官方验证版本) ..."
        info "如需跳过: Ctrl+C 后运行 SKIP_FLASH_ATTN=1 bash setup.sh"
        pip install "flash-attn==2.8.3" --no-build-isolation \
            || warn "flash-attn 安装失败, 已跳过 (训练将使用 sdpa 注意力)"
    else
        warn "未找到 nvcc, 跳过 flash-attn。如需安装: module load cuda 后执行 pip install flash-attn==2.8.3 --no-build-isolation"
    fi
else
    info "按设置跳过 flash-attn"
fi

# --------------------------------------------------------------------------
# 6. 可选: vllm (仅推理/强化学习需要, 训练无需)
# --------------------------------------------------------------------------
if [ "${WITH_VLLM:-0}" = "1" ]; then
    info "安装 vllm (体积较大, 请耐心等待) ..."
    pip install --upgrade "vllm>=0.17.0"
fi

# --------------------------------------------------------------------------
# 7. 环境自检
# --------------------------------------------------------------------------
info "运行环境自检 ..."
python "$SCRIPT_DIR/scripts/check_env.py" || true

echo
info "============================================================"
info "部署完成!"
info "后续步骤:"
info "  1. 把模型放入 ./Qwen3.8-27B-FP8 (或设置 MODEL_DIR)"
info "  2. 准备训练数据 ./data/train.jsonl (格式见 data/train_example.jsonl)"
info "  3. 交互式训练: bash train_lora.sh"
info "     Slurm 作业:  sbatch train_lora_slurm.sh"
info "============================================================"
