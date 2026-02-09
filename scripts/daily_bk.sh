#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/home/ec2-user/.local/lib/python3.9/site-packages:${PYTHONPATH:-}"

PROJECT_ROOT="/home/ec2-user/project"
OUTPUT_DIR="${PROJECT_ROOT}/scripts/output"

PY_TEST="${PROJECT_ROOT}/test/test_dog_vector.py"
PY_EMB="${PROJECT_ROOT}/scripts/dog_embedding.py"
PY_FAISS="${PROJECT_ROOT}/scripts/faiss_index.py"
PY_META="${PROJECT_ROOT}/scripts/dog_metadata.py"

SERVICE_NAME="pimfy.service"   # systemd 서비스명 (환경에 맞게 수정)

ts(){ date '+%Y-%m-%d %H:%M:%S'; }
log(){ echo "[$(ts)] $*"; }
START_TS=$(date +%s)
trap 'echo "[ERROR] $(ts) failed at line $LINENO: $BASH_COMMAND"; exit 1' ERR

# 1) output 디렉토리 보장
mkdir -p "$OUTPUT_DIR"

# 2) (선택) 벡터 테스트
if [[ -f "$PY_TEST" ]]; then
  log "사전 테스트 실행: $PY_TEST"
  python3 "$PY_TEST" || log "⚠️ 테스트 실패했지만 계속 진행"
fi

# 3) 임베딩/FAISS/메타데이터 순차 실행
log "임베딩 생성 시작"
python3 "$PY_EMB"

log "FAISS 인덱스 생성 시작"
python3 "$PY_FAISS"

log "메타데이터 생성 시작"
python3 "$PY_META"

# 4) 산출물 확인
[[ -s "${OUTPUT_DIR}/dog_embedding.pt" ]] || { echo "❌ 임베딩 없음"; exit 1; }
[[ -s "${OUTPUT_DIR}/faiss_dog.index"  ]] || { echo "❌ FAISS 없음"; exit 1; }
[[ -s "${OUTPUT_DIR}/dog_metadata.json" ]] || { echo "❌ 메타데이터 없음"; exit 1; }

log "산출물 확인 완료"

# 5) 서비스 리로드/재시작
if command -v systemctl >/dev/null 2>&1; then
  log "서비스 리로드 시도"
  if sudo systemctl reload "$SERVICE_NAME"; then
    log "systemd reload 성공"
  else
    log "reload 실패 → restart"
    sudo systemctl restart "$SERVICE_NAME"
    log "systemd restart 완료"
  fi
else
  log "systemctl 없음 — 서비스 수동 재시작 필요"
fi

ELAPSED=$(( $(date +%s) - START_TS ))
log "배포 완료 ✅ (경과: ${ELAPSED}s)"
