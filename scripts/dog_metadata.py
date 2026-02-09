# scripts/generate_dog_metadata.py

import pandas as pd
import json
import os
import re
from datetime import datetime

def main():
    csv_path = "/home/ec2-user/project/data/dog_test.tsv"
    output_path = "output/dog_metadata.json"

    # 1. CSV 전체 불러오기
    df = pd.read_csv(csv_path, sep='\t')

    # 2. null 값 처리: NaN → 빈 문자열
    df = df.fillna("")

# ==========================================
    # 4. [핵심] 나이(age) 계산 로직 추가
    # ==========================================
    current_year = datetime.now().year  # 2026년

    def calculate_age(birth_str):
        """
        birth 컬럼(예: '2021-05', '2019년생')에서 연도를 추출하여 나이 계산
        """
        # 값이 없거나 문자열이 아니면 0살 처리
        if not isinstance(birth_str, str) or not birth_str.strip():
            return 0

        # 정규식으로 숫자 4자리(연도) 찾기
        match = re.search(r'\d{4}', birth_str)
        if match:
            birth_year = int(match.group())
            # 미래 연도 데이터 방지
            if birth_year > current_year:
                return 0
            # 한국식 나이 계산 원하면 +1 추가, 지금은 만 나이(연도차) 기준
            return current_year - birth_year

        return 0  # 연도를 못 찾으면 0 반환

    # 'birth' 컬럼이 있으면 'age' 계산, 없으면 0으로 채움
    if "birth" in df.columns:
        df["age"] = df["birth"].apply(calculate_age)
        print("✅ 나이(age) 계산 완료 (birth 컬럼 기반)")
    else:
        df["age"] = 0
        print("⚠️ 경고: 'birth' 컬럼이 없어 나이를 0으로 설정했습니다.")

    # 3. tags 컬럼만 list로 변환
    if "tags" in df.columns:
        df["tags"] = df["tags"].apply(lambda x: x.split(",") if isinstance(x, str) and x else [])

    # 4. JSON 변환
    metadata = df.to_dict(orient="records")

    # 5. 저장
    os.makedirs("output", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"✅ dog_metadata.json 저장 완료 ({len(metadata)}마리)")
    print(f"📁 경로: {output_path}")

if __name__ == "__main__":
    main()
