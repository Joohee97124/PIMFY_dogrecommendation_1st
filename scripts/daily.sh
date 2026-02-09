#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/home/ec2-user/.local/lib/python3.9/site-packages:${PYTHONPATH:-}"

PROJECT_ROOT="/home/ec2-user/project"
OUTPUT_DIR="${PROJECT_ROOT}/scripts/output"

# 스크립트 경로 정의
SH_DATA_GET="${PROJECT_ROOT}/data/data_get.sh"
PY_VECTOR_GEN="${PROJECT_ROOT}/test/test_dog_vector.py"  # 벡터 생성 겸 테스트
PY_EMB="${PROJECT_ROOT}/scripts/dog_embedding.py"
PY_FAISS="${PROJECT_ROOT}/scripts/faiss_index.py"
PY_META="${PROJECT_ROOT}/scripts/dog_metadata.py"

SERVICE_NAME="pimfy.service"   # systemd 서비스명

ts(){ date '+%Y-%m-%d %H:%M:%S'; }
log(){ echo "[$(ts)] $*"; }
START_TS=$(date +%s)
trap 'echo "[ERROR] $(ts) failed at line $LINENO: $BASH_COMMAND"; exit 1' ERR

# ---------------------------------------------------------
# 1) Output 디렉토리 생성
# ---------------------------------------------------------
mkdir -p "$OUTPUT_DIR"

# ---------------------------------------------------------
# 2) DB 데이터 최신화 (가장 중요)
# ---------------------------------------------------------
log "📡 최신 데이터 다운로드 시작 (data_get.sh)"
if [[ -f "$SH_DATA_GET" ]]; then
  # data 디렉토리로 이동해서 실행해야 dog_test.tsv가 올바른 위치에 생성됨
  (cd "${PROJECT_ROOT}/data" && ./data_get.sh)
else
  log "❌ data_get.sh 파일을 찾을 수 없습니다: $SH_DATA_GET"
  exit 1
fi

# ---------------------------------------------------------
# 3) 통합 벡터 생성 (test_dog_vector.py)
# ---------------------------------------------------------
# 이 스크립트가 'dog_total_vector.npy'를 생성하므로 필수 단계입니다.
log "🧬 통합 벡터 생성 시작 (test_dog_vector.py)"
if [[ -f "$PY_VECTOR_GEN" ]]; then
  python3 "$PY_VECTOR_GEN"
else
  log "❌ 벡터 생성 스크립트 없음: $PY_VECTOR_GEN"
  exit 1
fi

# ---------------------------------------------------------
# 4) 임베딩 / FAISS / 메타데이터 순차 실행
# ---------------------------------------------------------
log "🚀 임베딩(PT) 변환 시작"
python3 "$PY_EMB"

log "🔍 FAISS 인덱스 생성 시작"
python3 "$PY_FAISS"

log "📄 메타데이터(JSON) 생성 시작"
# 주의: dog_metadata.py 내부에서 'dog_test.tsv'를 읽도록 수정되어 있어야 함
python3 "$PY_META"

# ---------------------------------------------------------
# 5) 산출물 검증
# ---------------------------------------------------------
[[ -s "${OUTPUT_DIR}/dog_embedding.pt" ]] || { echo "❌ 실패: 임베딩 파일 없음"; exit 1; }
[[ -s "${OUTPUT_DIR}/faiss_dog.index"  ]] || { echo "❌ 실패: FAISS 인덱스 없음"; exit 1; }
[[ -s "${OUTPUT_DIR}/dog_metadata.json" ]] || { echo "❌ 실패: 메타데이터 없음"; exit 1; }

log "✅ 모든 산출물 생성 확인 완료"

# ---------------------------------------------------------
# 6) 서비스 재시작
# ---------------------------------------------------------
if command -v systemctl >/dev/null 2>&1; then
  log "🔄 서비스($SERVICE_NAME) 재시작 시도"
  # reload가 지원되지 않으므로 바로 restart 수행
  sudo systemctl restart "$SERVICE_NAME"
  log "✅ systemd restart 완료"
else
  log "⚠️ systemctl 없음 — 서비스를 수동으로 재시작해주세요."
fi

ELAPSED=$(( $(date +%s) - START_TS ))
log "🎉 배포 파이프라인 완료 (소요시간: ${ELAPSED}초)"
