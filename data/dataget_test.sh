#!/usr/bin/env bash
set -euo pipefail

DB_HOST="lyrom.cafe24.com"
DB_PORT="3306"
DB_NAME="lyrom"
DB_USER="lyrom"
DB_PASS="inday23Pim"

echo "[INFO] Cafe24 DB 데이터 1줄 SELECT 테스트 (한글 정상 출력)"

mysql -h "$DB_HOST" -P "$DB_PORT" -u "$DB_USER" -p"$DB_PASS" \
  --default-character-set=utf8mb4 \
  --skip-binary-as-hex \
  "$DB_NAME" -e "
SELECT
  uid,
  CAST(ordernum AS CHAR CHARACTER SET utf8mb4) AS ordernum,
  CAST(name     AS CHAR CHARACTER SET utf8mb4) AS name,
  CAST(subject  AS CHAR CHARACTER SET utf8mb4) AS subject
FROM homeprotection
LIMIT 1;
"

echo "[INFO] 테스트 완료"
