#!/usr/bin/env bash
# ARES 2.0 on SHARCNET (no Conda).
# Place in the thu-ml/ares repository root. Safe to rerun after a failed install.
set -Eeuo pipefail

info() { printf '\n[INFO] %s\n' "$*"; }
die()  { printf '\n[ERROR] %s\n' "$*" >&2; exit 1; }

[[ -z "${VIRTUAL_ENV:-}" ]] || die "Deactivate your existing virtual environment before running this script."

# Load the same OpenCV module as the existing YOLO setup.
module load StdEnv/2023
module load gcc/12.3
module load python/3.11
module load cuda/12.2
module load opencv/4.11.0

OPENCV_PYTHON_PATH="${OPENCV_PYTHON_PATH:-/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v4/CUDA/gcc12/cuda12.2/opencv/4.11.0/lib/python3.11/site-packages}"
[[ -d "$OPENCV_PYTHON_PATH" ]] || die "OpenCV Python path not found: $OPENCV_PYTHON_PATH. Set OPENCV_PYTHON_PATH for this node."
export PYTHONPATH="$OPENCV_PYTHON_PATH${PYTHONPATH:+:$PYTHONPATH}"

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$PROJECT_DIR"
[[ -f setup.py && -d ares && -d detection ]] || die "Place this file in the thu-ml/ares repository root."
VENV="$PROJECT_DIR/.ares_env"

python - <<'PYTHON'
import sys
assert sys.version_info[:2] == (3, 11), f"Expected Python 3.11, got {sys.version}"
PYTHON

if [[ ! -e "$VENV" && ! -L "$VENV" ]]; then
    [[ "${ARES_RESUME_MMCV:-0}" != 1 ]] || die "Cannot resume: .ares_env does not exist."
    info "Creating virtual environment: $VENV"
    python -m venv "$VENV"
else
    [[ -x "$VENV/bin/python" ]] || die "Existing .ares_env is invalid. Remove or rename it before rerunning."
    info "Reusing existing environment: $VENV"
fi
source "$VENV/bin/activate"
python -c 'import sys; assert sys.version_info[:2] == (3, 11)'
info "Python: $(python --version)"
if [[ "${ARES_RESUME_MMCV:-0}" == 1 ]]; then
    info "Resuming at MMCV; preserving previously installed packages..."
    CONSTRAINTS="$VENV/ares-constraints.txt"
    [[ -f "$CONSTRAINTS" ]] || die "Missing constraints from previous install. Run without ARES_RESUME_MMCV first."
    export PIP_CONSTRAINT="$CONSTRAINTS"
    python - <<'PYTHON'
import torch, torchvision, numpy, cv2, mmengine
assert torch.__version__ == '2.0.1+cu118', torch.__version__
assert torchvision.__version__ == '0.15.2+cu118', torchvision.__version__
assert numpy.__version__ == '1.26.4', numpy.__version__
assert cv2.__version__.startswith('4.11.'), cv2.__version__
assert mmengine.__version__.split('+')[0] == '0.8.4', mmengine.__version__
print('Previous installation prerequisites: OK')
PYTHON
else
# Keep pkg_resources available for older OpenMMLab packages.
python -m pip install --only-binary=:all: 'setuptools>=65.5,<81' wheel

# Prevent dependency resolution from replacing the older CUDA stack or NumPy 1.x.
CONSTRAINTS="$VENV/ares-constraints.txt"
cat > "$CONSTRAINTS" <<'CONSTRAINTS_EOF'
numpy==1.26.4
pandas==1.5.3
scipy==1.10.1
torch==2.0.1+cu118
torchvision==0.15.2+cu118
timm==0.9.7
mmengine==0.8.4
mmcv==2.0.0
mmdet==3.1.0
yapf==0.40.1
Pillow>=9.4,<11
matplotlib>=3.7,<3.10
setuptools>=65.5,<81
CONSTRAINTS_EOF
export PIP_CONSTRAINT="$CONSTRAINTS"

info "Installing NumPy 1.x and compatible scientific packages first..."
python -m pip install --only-binary=:all: numpy==1.26.4 pandas==1.5.3 scipy==1.10.1 'Pillow>=9.4,<11'

# Fail early if the cluster's OpenCV binary cannot work with NumPy 1.x.
info "Checking SHARCNET OpenCV (no pip OpenCV installation)..."
python - <<'PYTHON'
import cv2
import numpy as np
assert np.__version__ == '1.26.4', np.__version__
assert cv2.__version__.startswith('4.11.'), cv2.__version__
x = np.zeros((32, 32, 3), dtype=np.uint8)
assert cv2.resize(x, (16, 16)).shape == (16, 16, 3)
print('NumPy:', np.__version__, 'OpenCV:', cv2.__version__, cv2.__file__)
PYTHON

info "Installing PyTorch and torchvision CUDA 11.8 wheels..."
python -m pip install --only-binary=:all: \
    'torch==2.0.1+cu118' 'torchvision==0.15.2+cu118' \
    --index-url https://download.pytorch.org/whl/cu118

info "Installing ARES and OpenMMLab runtime dependencies..."
# MMEngine/MMCV/MMDetection installed without automatic dependencies below,
# because the site-provided cv2 module need not have pip package metadata.
python -m pip install --only-binary=:all: \
    timm==0.9.7 tqdm==4.65.0 gdown==4.7.1 PyYAML==6.0.1 \
    addict rich termcolor yapf==0.40.1 'matplotlib>=3.7,<3.10' \
    pycocotools shapely six terminaltables

info "Installing MMEngine 0.8.4..."
python -m pip install --no-deps --only-binary=:all: mmengine==0.8.4

fi

info "Installing MMCV 2.0.0 (full CUDA-ops package)..."
MMCV_WHEEL="https://download.openmmlab.com/mmcv/dist/cu118/torch2.0.0/mmcv-2.0.0-cp311-cp311-manylinux1_x86_64.whl"
if python -m pip install --no-index --no-deps --only-binary=:all: mmcv==2.0.0; then
    info "MMCV installed or already present; will check binary operators."
else
    [[ "${ARES_ALLOW_EXTERNAL_MMCV:-0}" == 1 ]] || die "No matching site MMCV wheel found. If site policy permits external wheels, rerun with ARES_ALLOW_EXTERNAL_MMCV=1. Otherwise ask Alliance support for a torch 2.0.1/cu118 compatible MMCV wheel."
    # Restrict the override to this pip subprocess, not the whole environment.
    # The Alliance software stack may intentionally disable manylinux wheels.
    CLEAN_PYTHONPATH="$(python - <<'PYTHON'
import os
bad = '/cvmfs/soft.computecanada.ca/custom/python/site-packages'
print(os.pathsep.join(p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep)
                      if p and p.rstrip('/') != bad))
PYTHON
)"
    info "Checking whether upstream wheel tags are accepted with the site manylinux hook removed..."
    PYTHONPATH="$CLEAN_PYTHONPATH" python - <<'PYTHON'
from pip._vendor.packaging.tags import sys_tags
assert any(str(t) == 'cp311-cp311-manylinux1_x86_64' for t in sys_tags()), (
    'Wheel tag still unsupported. Do not rename or retag the wheel; contact site support.')
PYTHON
    info "Installing official external MMCV wheel (unsupported by the site software stack; runtime checks required)..."
    PYTHONPATH="$CLEAN_PYTHONPATH" python -m pip install --no-deps --only-binary=:all: "$MMCV_WHEEL"
fi

# Test compiled extension immediately, before installing the rest.
python - <<'PYTHON'
import torch
import mmcv
from mmcv.ops import nms
assert mmcv.__version__.split("+")[0] == "2.0.0", mmcv.__version__
boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.]])
scores = torch.tensor([0.9, 0.8])
_, keep = nms(boxes, scores, 0.5)
assert keep.tolist() == [0], keep
print('MMCV', mmcv.__version__, 'CPU NMS: OK')
if torch.cuda.is_available():
    _, keep = nms(boxes.cuda(), scores.cuda(), 0.5)
    assert keep.cpu().tolist() == [0], keep
    print('MMCV CUDA NMS: OK')
else:
    print('CUDA validation deferred to allocated GPU node.')
PYTHON

info "Installing MMDetection 3.1.0..."
python -m pip install --no-deps --only-binary=:all: mmdet==3.1.0

# ARES setup.py imports ares, so dependencies must be visible during metadata generation.
# Its original pandas/scipy pins differ from the Python 3.11-compatible choices.
# OpenMIM is not required at runtime when installing the packages directly.
info "Installing ARES in editable mode..."
python -m pip install --no-deps --no-build-isolation -e .

info "Checking imports, versions, and actual operators..."
python - <<'PYTHON'
import sys
import torch
import torchvision
import numpy as np
import pandas
import scipy
import cv2
import mmcv
import mmengine
import mmdet
import ares
from mmcv.ops import nms
from ares.attack import PGD, BIM, MIM
from ares.attack.detection.attacker import UniversalAttacker

assert torch.__version__ == '2.0.1+cu118', torch.__version__
assert torchvision.__version__ == '0.15.2+cu118', torchvision.__version__
assert np.__version__ == '1.26.4', np.__version__
assert mmcv.__version__.split('+')[0] == '2.0.0', mmcv.__version__
assert mmengine.__version__.split('+')[0] == '0.8.4', mmengine.__version__
assert mmdet.__version__.split('+')[0] == '3.1.0', mmdet.__version__
assert cv2.__version__.startswith('4.11.'), cv2.__version__
print('Python:', sys.version.split()[0])
print('Torch:', torch.__version__, 'CUDA runtime:', torch.version.cuda)
print('Torchvision:', torchvision.__version__)
print('NumPy:', np.__version__, 'Pandas:', pandas.__version__, 'SciPy:', scipy.__version__)
print('OpenCV:', cv2.__version__, cv2.__file__)
print('MMCV:', mmcv.__version__, 'MMEngine:', mmengine.__version__, 'MMDetection:', mmdet.__version__)
print('ARES:', ares.__version__, ares.__file__)
assert torch.from_numpy(np.zeros(4, dtype=np.float32)).shape == (4,)
boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.]])
scores = torch.tensor([0.9, 0.8])
_, keep = nms(boxes, scores, 0.5)
assert keep.tolist() == [0], keep
print('MMCV CPU NMS: OK')
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    x = torch.ones(4, device='cuda')
    assert (x + 1).sum().item() == 8
    _, keep = nms(boxes.cuda(), scores.cuda(), 0.5)
    assert keep.cpu().tolist() == [0], keep
    print('CUDA and MMCV CUDA NMS: OK')
else:
    print('CUDA not available on this node; repeat GPU checks in an allocated GPU job.')
print('PGD / BIM / MIM / UniversalAttacker imports: OK')
PYTHON

python -m pip freeze > "$PROJECT_DIR/ares_environment.txt"
info "Installation and available runtime checks complete."
info "For each new shell or Slurm job, use:"
cat <<ACTIVATE_EOF
module load StdEnv/2023 gcc/12.3 python/3.11 cuda/12.2 opencv/4.11.0
export PYTHONPATH="$OPENCV_PYTHON_PATH\${PYTHONPATH:+:\$PYTHONPATH}"
source "$VENV/bin/activate"
ACTIVATE_EOF
