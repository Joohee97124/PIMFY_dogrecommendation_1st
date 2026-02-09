#!/usr/bin/env bash
set -euo pipefail

# ===== 공통 로깅/트랩 =====
START_TS=$(date +%s)
ts() { date '+%Y-%m-%d %H:%M:%S'; }
duration() { echo "$(( $(date +%s) - START_TS ))s"; }
trap 'echo "[ERROR] $(ts) failed at line $LINENO: $BASH_COMMAND"; exit 1' ERR
log() { echo "[$(ts)] $*"; }

# ===== 설정 =====
DB_HOST="lyrom.cafe24.com"
DB_PORT="3306"
DB_NAME="lyrom"
DB_USER="lyrom"
DB_PASS="inday23Pim"
export MYSQL_PWD="${DB_PASS}"

OUT_DIR="./"
mkdir -p "$OUT_DIR"
OUT_TSV="${OUT_DIR}/dog_test.tsv"
OUT_CSV="${OUT_DIR}/dog_test.csv"
OUT_TSV_TMP="${OUT_TSV}.part"

ROW_LIMIT=""   # 예: "100"

# ===== 헤더(열 순서 고정) =====
HEADER_TSV=$'uid\tname\tsubject\tstate\tshelter_region\tgender\tneuter\tbirth\tweight\ttags\trescue_story\tpersonality_detail\tadditional_info\tregion\ttemp_period\taddinfo13sub01\taddinfo13sub02\tpickup\thouse_type\tetc_condition\tvaccine\thealth_check\tillness\thealth_etc\taddinfo21\taddinfo22\td_regis\ts_pic01\tclick\tsnsinfo\tytinfo\tyear\tmonth\thistory\ttype_1_score\ttype_1_desc\ttype_1_comment\ttype_2_score\ttype_2_desc\ttype_2_comment\ttype_3_score\ttype_3_desc\ttype_3_comment\ttype_4_score\ttype_4_desc\ttype_4_comment\ttype_5_score\ttype_5_desc\ttype_5_comment\ttype_6_score\ttype_6_desc\ttype_6_comment\ttype_7_score\ttype_7_desc\ttype_7_comment\ttype_8_score\ttype_8_desc\ttype_8_comment\ttype_9_score\ttype_9_desc\ttype_9_comment\ttype_10_score\ttype_10_desc\ttype_10_comment'

# ===== SQL 구성 (각 컬럼을 "개별 컬럼"으로 SELECT; 탭은 공백으로, 개행/캐리지리턴 제거) =====
log "SQL 구성 시작"
SQL=$(cat <<'SQL'
SET SESSION sql_mode=(SELECT REPLACE(@@sql_mode,'ONLY_FULL_GROUP_BY',''));
SET SESSION group_concat_max_len = 10000;

SELECT
  COALESCE(hp.uid,0)                                             AS uid,

  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.name,''),        '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS name,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.subject,''),     '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS subject,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.state,''),       '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS state,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.addinfo02,''),   '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS shelter_region,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.addinfo03,''),   '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS gender,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.addinfo04,''),   '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS neuter,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.addinfo05,''),   '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS birth,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.addinfo07,''),   '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS weight,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.addinfo08,''),   '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS tags,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.addinfo09,''),   '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS rescue_story,

  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.addinfo10,''),   '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS personality_detail,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.addinfo11,''),   '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS additional_info,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.addinfo12,''),   '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS region,

  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.addinfo13,''),   '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS temp_period,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.addinfo13sub01,''),'\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')        AS addinfo13sub01,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.addinfo13sub02,''),'\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')        AS addinfo13sub02,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.addinfo14,''),   '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS pickup,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.addinfo15,''),   '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS house_type,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.addinfo16,''),   '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS etc_condition,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.addinfo17,''),   '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS vaccine,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.addinfo18,''),   '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS health_check,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.addinfo19,''),   '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS illness,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.addinfo20,''),   '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS health_etc,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.addinfo21,''),   '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS addinfo21,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.addinfo22,''),   '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS addinfo22,

  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.d_regis,''),     '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS d_regis,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hp.s_pic01,''),     '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS s_pic01,

  COALESCE(hp.hit,0)                                             AS click,

  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hs1.snsinfo,''),    '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS snsinfo,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hs2.ytinfo,''),     '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS ytinfo,
  COALESCE(hs3.year,0)                                           AS year,
  COALESCE(hs3.month,0)                                          AS month,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(hs3.content,''),    '\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ')          AS history,

  COALESCE(MAX(CASE WHEN hs4.type=1  THEN hs4.addinfo01 END),0)  AS type_1_score,
  COALESCE(MAX(CASE WHEN hs4.type=1  THEN hs4.addinfo02 END),0)  AS type_1_desc,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(MAX(CASE WHEN hs4.type=1  THEN hs4.addinfo03 END),''),'\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ') AS type_1_comment,

  COALESCE(MAX(CASE WHEN hs4.type=2  THEN hs4.addinfo01 END),0)  AS type_2_score,
  COALESCE(MAX(CASE WHEN hs4.type=2  THEN hs4.addinfo02 END),0)  AS type_2_desc,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(MAX(CASE WHEN hs4.type=2  THEN hs4.addinfo03 END),''),'\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ') AS type_2_comment,

  COALESCE(MAX(CASE WHEN hs4.type=3  THEN hs4.addinfo01 END),0)  AS type_3_score,
  COALESCE(MAX(CASE WHEN hs4.type=3  THEN hs4.addinfo02 END),0)  AS type_3_desc,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(MAX(CASE WHEN hs4.type=3  THEN hs4.addinfo03 END),''),'\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ') AS type_3_comment,

  COALESCE(MAX(CASE WHEN hs4.type=4  THEN hs4.addinfo01 END),0)  AS type_4_score,
  COALESCE(MAX(CASE WHEN hs4.type=4  THEN hs4.addinfo02 END),0)  AS type_4_desc,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(MAX(CASE WHEN hs4.type=4  THEN hs4.addinfo03 END),''),'\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ') AS type_4_comment,

  COALESCE(MAX(CASE WHEN hs4.type=5  THEN hs4.addinfo01 END),0)  AS type_5_score,
  COALESCE(MAX(CASE WHEN hs4.type=5  THEN hs4.addinfo02 END),0)  AS type_5_desc,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(MAX(CASE WHEN hs4.type=5  THEN hs4.addinfo03 END),''),'\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ') AS type_5_comment,

  COALESCE(MAX(CASE WHEN hs4.type=6  THEN hs4.addinfo01 END),0)  AS type_6_score,
  COALESCE(MAX(CASE WHEN hs4.type=6  THEN hs4.addinfo02 END),0)  AS type_6_desc,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(MAX(CASE WHEN hs4.type=6  THEN hs4.addinfo03 END),''),'\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ') AS type_6_comment,

  COALESCE(MAX(CASE WHEN hs4.type=7  THEN hs4.addinfo01 END),0)  AS type_7_score,
  COALESCE(MAX(CASE WHEN hs4.type=7  THEN hs4.addinfo02 END),0)  AS type_7_desc,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(MAX(CASE WHEN hs4.type=7  THEN hs4.addinfo03 END),''),'\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ') AS type_7_comment,

  COALESCE(MAX(CASE WHEN hs4.type=8  THEN hs4.addinfo01 END),0)  AS type_8_score,
  COALESCE(MAX(CASE WHEN hs4.type=8  THEN hs4.addinfo02 END),0)  AS type_8_desc,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(MAX(CASE WHEN hs4.type=8  THEN hs4.addinfo03 END),''),'\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ') AS type_8_comment,

  COALESCE(MAX(CASE WHEN hs4.type=9  THEN hs4.addinfo01 END),0)  AS type_9_score,
  COALESCE(MAX(CASE WHEN hs4.type=9  THEN hs4.addinfo02 END),0)  AS type_9_desc,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(MAX(CASE WHEN hs4.type=9  THEN hs4.addinfo03 END),''),'\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ') AS type_9_comment,

  COALESCE(MAX(CASE WHEN hs4.type=10 THEN hs4.addinfo01 END),0)  AS type_10_score,
  COALESCE(MAX(CASE WHEN hs4.type=10 THEN hs4.addinfo02 END),0)  AS type_10_desc,
  REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(MAX(CASE WHEN hs4.type=10 THEN hs4.addinfo03 END),''),'\\','\\\\'), '"','""'), CHAR(9),' '), '\r',''), '\n',' ') AS type_10_comment

FROM homeprotection hp
LEFT JOIN homeprotectionsub01 hs1 ON hs1.puid = hp.uid
LEFT JOIN homeprotectionsub02 hs2 ON hs2.puid = hp.uid
LEFT JOIN homeprotectionsub03 hs3 ON hs3.puid = hp.uid
LEFT JOIN homeprotectionsub04 hs4 ON hs4.puid = hp.uid
WHERE hp.ordernum LIKE '%-01-%' AND hp.state = '임보가능'
GROUP BY hp.uid
SQL
)
if [[ -n "${ROW_LIMIT}" ]]; then
  SQL="${SQL}"$'\n'"LIMIT ${ROW_LIMIT};"
else
  SQL="${SQL}"$'\n'";"
fi
log "SQL 구성 완료 (length=${#SQL} chars)"

# ===== 실행: TSV 생성 =====
log "헤더( TSV ) 쓰기 → ${OUT_TSV_TMP}"
printf '%s\n' "$HEADER_TSV" > "$OUT_TSV_TMP"

log "mysql → TSV 추출 시작 (host=${DB_HOST} db=${DB_NAME})"
# --batch(--raw 포함) + --skip-column-names : 컬럼 사이를 탭으로 구분해서 한 줄에 출력
mysql -h "$DB_HOST" -P "$DB_PORT" -u "$DB_USER" -p"$DB_PASS" \
  --default-character-set=utf8mb4 --batch --raw --skip-column-names \
  --connect-timeout=30 \
  "$DB_NAME" -e "$SQL" >> "$OUT_TSV_TMP" 2> >(sed 's/^/[mysql] /' >&2)
log "mysql TSV 추출 완료"

# ===== TSV 유효성(필드수) 빠르게 확인 (선택)
awk -F'\t' '{print NR, NF}' "$OUT_TSV_TMP" | head -n 5 || true

mv -f "$OUT_TSV_TMP" "$OUT_TSV"
log "TSV 저장 완료 → ${OUT_TSV}"


