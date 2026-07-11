#!/usr/bin/env bash
# Download Qwen2.5-VL-7B, Medusa, ViSpec, and ScienceQA for the short demo.
# This file is intended for a Linux inference server. Run it once before the demo.

set -Eeuo pipefail

ASSET_ROOT="${ASSET_ROOT:-/data/vispec}"
MODEL_ROOT="${MODEL_ROOT:-${ASSET_ROOT}/models}"
DATA_ROOT="${DATA_ROOT:-${ASSET_ROOT}/bench_data}"
HF_CACHE_ROOT="${HF_CACHE_ROOT:-${DATA_ROOT}/huggingface_cache}"
MIRROR_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
OFFICIAL_ENDPOINT="https://huggingface.co"
ALLOW_OFFICIAL_FALLBACK="${ALLOW_OFFICIAL_FALLBACK:-1}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

QWEN_BASE_DIR="${MODEL_ROOT}/base/Qwen2.5-VL-7B-Instruct"
QWEN_VISPEC_DIR="${MODEL_ROOT}/ours/ViSpec-Qwen2.5-VL-7B-Instruct"
QWEN_MEDUSA_DIR="${MODEL_ROOT}/medusa/Qwen2.5-VL-7B-Instruct"

export HF_HOME="${HF_CACHE_ROOT}"
export HF_HUB_CACHE="${HF_CACHE_ROOT}/hub"
export HF_DATASETS_CACHE="${HF_CACHE_ROOT}/datasets"
export HUGGINGFACE_HUB_CACHE="${HF_HUB_CACHE}"
export HF_HUB_DISABLE_TELEMETRY=1

log() {
  printf '\n[%s] %s\n' "$(date '+%H:%M:%S')" "$*"
}

die() {
  printf '\nERROR: %s\n' "$*" >&2
  exit 1
}

command -v "${PYTHON_BIN}" >/dev/null 2>&1 \
  || die "Python executable not found: ${PYTHON_BIN}"

mkdir -p \
  "${MODEL_ROOT}/base" \
  "${MODEL_ROOT}/ours" \
  "${MODEL_ROOT}/medusa" \
  "${DATA_ROOT}" \
  "${HF_HUB_CACHE}" \
  "${HF_DATASETS_CACHE}"

available_kb="$(df -Pk "${ASSET_ROOT}" | awk 'NR == 2 {print $4}')"
if [[ "${available_kb}" =~ ^[0-9]+$ ]] && (( available_kb < 30 * 1024 * 1024 )); then
  log "WARNING: less than 30 GiB is currently free under ${ASSET_ROOT}."
  log "The Qwen base model and two draft checkpoints may require more space."
fi

if ! "${PYTHON_BIN}" -c 'import huggingface_hub, datasets' >/dev/null 2>&1; then
  log "Installing download helpers because huggingface_hub/datasets are missing"
  pip_args=()
  if [[ -z "${VIRTUAL_ENV:-}" ]]; then
    pip_args+=(--user)
  fi
  "${PYTHON_BIN}" -m pip install "${pip_args[@]}" \
    'huggingface_hub==0.30.2' \
    'datasets==3.5.0'
fi

download_model_from_endpoint() {
  local repo_id="$1"
  local destination="$2"
  local endpoint="$3"
  local revision="$4"

  HF_ENDPOINT="${endpoint}" "${PYTHON_BIN}" - \
    "${repo_id}" "${destination}" "${endpoint}" "${revision}" <<'PY'
import os
from pathlib import Path
import sys

from huggingface_hub import snapshot_download

repo_id, destination, endpoint, revision = sys.argv[1:]
Path(destination).mkdir(parents=True, exist_ok=True)
snapshot_download(
    repo_id=repo_id,
    local_dir=destination,
    endpoint=endpoint,
    revision=revision or None,
    token=os.environ.get("HF_TOKEN") or None,
    resume_download=True,
)
print(f"Downloaded {repo_id} -> {destination}")
PY
}

download_model() {
  local repo_id="$1"
  local destination="$2"
  local revision="${3:-}"

  log "Downloading ${repo_id} from ${MIRROR_ENDPOINT}"
  if download_model_from_endpoint \
    "${repo_id}" "${destination}" "${MIRROR_ENDPOINT}" "${revision}"; then
    return 0
  fi

  if [[ "${ALLOW_OFFICIAL_FALLBACK}" == "1" ]]; then
    log "Mirror download failed; retrying ${repo_id} from ${OFFICIAL_ENDPOINT}"
    download_model_from_endpoint \
      "${repo_id}" "${destination}" "${OFFICIAL_ENDPOINT}" "${revision}"
  else
    die "Failed to download ${repo_id} from ${MIRROR_ENDPOINT}"
  fi
}

verify_sha256() {
  local path="$1"
  local expected="$2"

  "${PYTHON_BIN}" - "${path}" "${expected}" <<'PY'
import hashlib
from pathlib import Path
import sys

path = Path(sys.argv[1])
expected = sys.argv[2].lower()
digest = hashlib.sha256()
with path.open("rb") as stream:
    for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
        digest.update(block)
actual = digest.hexdigest()
if actual != expected:
    raise RuntimeError(
        f"SHA-256 mismatch for {path}: expected {expected}, got {actual}"
    )
print(f"SHA-256 verified: {path}")
PY
}

prepare_scienceqa_from_endpoint() {
  local endpoint="$1"

  HF_ENDPOINT="${endpoint}" "${PYTHON_BIN}" - \
    "${HF_DATASETS_CACHE}" <<'PY'
import os
import sys

from datasets import load_dataset

cache_dir = sys.argv[1]
dataset = load_dataset(
    "derek-thomas/ScienceQA",
    cache_dir=cache_dir,
)
expected_splits = {"train", "validation", "test"}
missing = expected_splits.difference(dataset.keys())
if missing:
    raise RuntimeError(f"ScienceQA is missing splits: {sorted(missing)}")
print(
    "ScienceQA prepared: "
    + ", ".join(f"{name}={len(dataset[name])}" for name in sorted(expected_splits))
)
print(f"Dataset cache: {cache_dir}")
PY
}

prepare_scienceqa() {
  log "Downloading and preparing derek-thomas/ScienceQA from ${MIRROR_ENDPOINT}"
  if prepare_scienceqa_from_endpoint "${MIRROR_ENDPOINT}"; then
    return 0
  fi

  if [[ "${ALLOW_OFFICIAL_FALLBACK}" == "1" ]]; then
    log "Mirror dataset download failed; retrying ScienceQA from ${OFFICIAL_ENDPOINT}"
    prepare_scienceqa_from_endpoint "${OFFICIAL_ENDPOINT}"
  else
    die "Failed to prepare ScienceQA from ${MIRROR_ENDPOINT}"
  fi
}

validate_model_dir() {
  local label="$1"
  local directory="$2"

  [[ -f "${directory}/config.json" ]] \
    || die "${label} is incomplete: missing ${directory}/config.json"

  if ! find "${directory}" -maxdepth 1 -type f \
    \( -name '*.safetensors' -o -name 'pytorch_model*.bin' \) \
    -print -quit | grep -q .; then
    die "${label} is incomplete: no model weight file found in ${directory}"
  fi
}

log "Asset root: ${ASSET_ROOT}"
log "Mirror endpoint: ${MIRROR_ENDPOINT}"

download_model \
  "Qwen/Qwen2.5-VL-7B-Instruct" \
  "${QWEN_BASE_DIR}"
download_model \
  "JLKang/ViSpec-Qwen2.5-VL-7B-Instruct" \
  "${QWEN_VISPEC_DIR}"
download_model \
  "ping69852/Medusa-Qwen2.5-VL-7B-Instruct" \
  "${QWEN_MEDUSA_DIR}" \
  "41b99cce57e1e5f3d573ad6f280460cf1dacd671"
verify_sha256 \
  "${QWEN_MEDUSA_DIR}/pytorch_model_fsdp.bin" \
  "b3c8e8eb8b9378e78cc2428e4b9dfe25624ff9a3127d803e4b32dc9874628944"

prepare_scienceqa

validate_model_dir "Qwen base model" "${QWEN_BASE_DIR}"
validate_model_dir "Qwen ViSpec checkpoint" "${QWEN_VISPEC_DIR}"
validate_model_dir "Qwen Medusa checkpoint" "${QWEN_MEDUSA_DIR}"

cat <<EOF

========================================================================
All publicly downloadable demo assets are ready.
========================================================================

Qwen base model:
  ${QWEN_BASE_DIR}
Qwen ViSpec checkpoint:
  ${QWEN_VISPEC_DIR}
Qwen Medusa checkpoint (community upload):
  ${QWEN_MEDUSA_DIR}

ScienceQA Hugging Face cache:
  ${HF_DATASETS_CACHE}

Benchmark data root:
  ${DATA_ROOT}

The benchmark runner automatically uses ${HF_CACHE_ROOT}
when --bench-dir is set to ${DATA_ROOT}.
EOF
