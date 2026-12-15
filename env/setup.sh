#!/usr/bin/env bash
# ============================================================================
# PathoAIDB 新集群环境一键部署脚本（Rocky 8.10 / Slurm 集群）
#
# 功能:
#   1. 若 ~/run/qwen_conda 下无 Miniconda，则下载安装（默认清华镜像，md5 校验）
#   2. 创建 conda 环境 qwen（Python 3.12）
#   3. 安装 torch 2.6.0 + torchvision 0.21.0（PyPI 版即 cu124 构建；官方 cu124 源较慢）
#   4. 安装 env/requirements.txt 锁定版本的全部训练依赖
#   5. 应用 2 个兼容补丁（deepspeed / transformers FP8，env/patches/）
#   6. 运行 scripts/check_env.py 自检
#
# 用法（在登录节点执行）:
#   bash env/setup.sh
#   SKIP_PATCH=1 bash env/setup.sh          # 跳过兼容补丁
#   CONDA_DIR=~/run/qwen_conda bash env/setup.sh
#
# 说明:
#   - 集群 /opt/app/anaconda3 只读且为 Python 3.8，不满足要求，故自建 Miniconda；
#     装到 ~/run/qwen_conda 可直接匹配各 Slurm 脚本里的 python 查找路径。
#   - 登录节点可联网，计算节点无外网 → 必须在登录节点完成安装。
#   - flash-attn / causal-conv1d 默认不装（训练脚本用 sdpa，功能完整、略慢）。
#   - 模型权重下载见 README（env/download_model_local.py 或 env/download_model.sh）。
# ============================================================================
set -euo pipefail

CONDA_DIR="${CONDA_DIR:-$HOME/run/qwen_conda}"
ENV_NAME="${CONDA_ENV_NAME:-qwen}"
ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$ENV_DIR/.." && pwd)"
MINICONDA_FILE="Miniconda3-py312_24.7.1-0-Linux-x86_64.sh"
MINICONDA_MD5="42b741595863f36e0fc215856758d0a6"
MINICONDA_URLS=(
  "https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/${MINICONDA_FILE}"
  "https://repo.anaconda.com/miniconda/${MINICONDA_FILE}"
)

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
info() { echo -e "${GREEN}[INFO]${NC} $*"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
die()  { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

info "登录节点需可访问 internet（计算节点无外网）。若走代理较慢，可先执行: unset http_proxy https_proxy all_proxy"

# --------------------------------------------------------------------------
# 1. Miniconda（装到 ~/run/qwen_conda，与各 Slurm 脚本路径一致）
# --------------------------------------------------------------------------
if [ ! -x "$CONDA_DIR/bin/conda" ]; then
    info "未找到 $CONDA_DIR/bin/conda，开始下载安装 Miniconda ..."
    WORK_DIR="$HOME/run/env_setup"
    mkdir -p "$WORK_DIR" "$(dirname "$CONDA_DIR")"
    cd "$WORK_DIR"
    ok=0
    for url in "${MINICONDA_URLS[@]}"; do
        info "下载: $url"
        if curl -fL --retry 3 --connect-timeout 20 -o "$MINICONDA_FILE" "$url"; then
            ok=1; break
        fi
        warn "下载失败，尝试下一个源"
    done
    [ "$ok" = "1" ] || die "Miniconda 下载失败，请检查网络"
    ACTUAL_MD5="$(md5sum "$MINICONDA_FILE" | awk '{print $1}')"
    [ "$ACTUAL_MD5" = "$MINICONDA_MD5" ] || die "Miniconda md5 不匹配: $ACTUAL_MD5 != $MINICONDA_MD5"
    info "md5 校验通过，安装到 $CONDA_DIR ..."
    bash "$MINICONDA_FILE" -b -p "$CONDA_DIR"
fi
# shellcheck disable=SC1091
source "$CONDA_DIR/etc/profile.d/conda.sh"

# --------------------------------------------------------------------------
# 2. conda 环境 qwen（Python 3.12）
# --------------------------------------------------------------------------
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    info "创建 conda 环境: $ENV_NAME (Python 3.12) ..."
    conda create -n "$ENV_NAME" python=3.12 -y
fi
conda activate "$ENV_NAME"
PYV="$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
[ "$PYV" = "3.12" ] || die "当前 Python 为 $PYV，必须是 3.12（flash-linear-attention 硬性要求）"
info "已激活环境: $ENV_NAME (Python $PYV) -> $(which python)"

# --------------------------------------------------------------------------
# 3. PyTorch 2.6.0 + torchvision 0.21.0（落定版本，勿用 --upgrade）
# --------------------------------------------------------------------------
if ! python -c "import torch" 2>/dev/null; then
    info "安装 PyTorch 2.6.0 + torchvision 0.21.0（PyPI 版即 cu124 构建）..."
    pip install --progress-bar off torch==2.6.0 torchvision==0.21.0
fi
python -c "import torch, torchvision; print('torch', torch.__version__, '| torchvision', torchvision.__version__, '| cuda_runtime', torch.version.cuda)"

# --------------------------------------------------------------------------
# 4. 训练依赖（锁定版本，见 env/requirements.txt）
# --------------------------------------------------------------------------
info "安装 env/requirements.txt ..."
pip install --progress-bar off -r "$ENV_DIR/requirements.txt"

# --------------------------------------------------------------------------
# 5. 兼容补丁（deepspeed 0.19.6 / transformers 5.16.1 + torch 2.6.0）
# --------------------------------------------------------------------------
if [ "${SKIP_PATCH:-0}" != "1" ]; then
    SITE_PKGS="$(python -c 'import site; print(site.getsitepackages()[0])')"
    info "应用兼容补丁（site-packages: $SITE_PKGS）..."
    python "$ENV_DIR/patches/fix_deepspeed_torch26_schema.py" "$SITE_PKGS"
    python "$ENV_DIR/patches/fix_transformers_fp8_tp_plan.py" "$SITE_PKGS"
fi

# --------------------------------------------------------------------------
# 6. 自检
# --------------------------------------------------------------------------
info "环境自检 ..."
cd "$ROOT"
python scripts/check_env.py || true

echo
info "============================================================"
info "部署完成！"
info "  激活环境: source $CONDA_DIR/etc/profile.d/conda.sh && conda activate $ENV_NAME"
info "  下一步  : 1) 确认权重已就位 ./Qwen3.8-27B-FP8（见 README）"
info "            2) sbatch eval/eval_slurm.sh 或 eval/infer_gold_base_slurm.sh 验证 GPU 节点"
info "            3) sbatch train/train_lora_slurm.sh 开始基线重训"
info "============================================================"
