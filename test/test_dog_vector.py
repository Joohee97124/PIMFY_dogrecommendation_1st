# test/test_dog_vector.py

import sys
import os
import pandas as pd
import numpy as np
import torch
import clip
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


'''
# ① 수치,범주형
from utils.dog_processing import get_numeric_and_categorical_vector

df = pd.read_csv("/root/project/data/dog_test.tsv", sep="\t")
vec = get_numeric_and_categorical_vector(df)

print("✅ 벡터 shape:", vec.shape)
print("🎯 첫 번째 강아지 수치형 벡터:", vec[0][:6])
print("🔷 첫 번째 강아지 범주형 벡터:", vec[0][6:])

np.save("output/dog_vector_test.npy", vec)

# ② tags
from utils.dog_processing import get_tags_vector
import pandas as pd
import numpy as np

# 데이터 로드
df = pd.read_csv("/root/project/data/dog_test.tsv", sep="\t")

# 태그 벡터 추출
tags_vec = get_tags_vector(df)

# 결과 확인
print("✅ 벡터 shape:", tags_vec.shape)
print("🎯 첫 번째 강아지의 태그 벡터:", tags_vec[0])

# 저장
os.makedirs("output", exist_ok=True)
np.save("output/dog_tags_vector_test.npy", tags_vec)

# ③ 행동점수
from utils.dog_processing import get_behavior_score_vector

df = pd.read_csv("/root/project/data/dog_test.tsv", sep="\t")
behavior_vec = get_behavior_score_vector(df)

print("✅ 벡터 shape:", behavior_vec.shape)
print("🎯 첫 번째 강아지 행동 벡터:", behavior_vec[0])

os.makedirs("output", exist_ok=True)
np.save("output/dog_behavior_vector_test.npy", behavior_vec)

# ④ KoBERT 진행 
from kobert_transformers import get_tokenizer
from transformers import BertModel
from utils.dog_processing import get_text_embedding

# 데이터 로드
df = pd.read_csv("/root/project/data/dog_test.tsv", sep="\t")

MODEL_NAME = 'skt/kobert-base-v1'
# 정확한 토크나이저 불러오기
tokenizer = get_tokenizer()
model = BertModel.from_pretrained(MODEL_NAME)

# 벡터 추출
kobert_vec = get_text_embedding(df, model, tokenizer)
print(kobert_vec.shape)  # → (강아지 수, 768)

np.save("output/dog_kobert_vector.npy", kobert_vec)
print("✅ KoBERT 벡터 저장 완료!")
print(kobert_vec[0][:10])  # 앞 10차원만 확인

# ⑤ 이미지 CLIP 임베딩 
# 경로 설정: 상위 디렉토리의 모듈 임포트 가능하도록
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# 함수 임포트
from utils.dog_processing import get_image_embedding  # 네 함수가 들어있는 위치에 맞게 경로 조정

# 데이터 불러오기
df = pd.read_csv("/root/project/data/dog_test.tsv", sep="\t")

# CLIP 모델 로드
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# 임베딩 추출
clip_vec = get_image_embedding(df, (model, preprocess))

# 테스트 출력
print("✅ 벡터 shape:", clip_vec.shape)
print("🎯 첫 번째 강아지 이미지 임베딩 벡터:", clip_vec.iloc[0].values[:5])  # 앞 5차원만 보기

# 벡터 저장
os.makedirs("output", exist_ok=True)
np.save("output/dog_clip_vector_test.npy", clip_vec.to_numpy().astype(np.float32)) 
'''

# ⑥ 전체 벡터 합치기
# 사용자 정의 함수 import
from utils.dog_processing import (
    get_numeric_and_categorical_vector,
    get_tags_vector,
    get_behavior_score_vector,
    get_text_embedding,
    get_image_embedding
)
from utils.dog_processing import build_dog_vector  # 이 build_dog_vector 함수가 저장된 파일

# 데이터 로드
df = pd.read_csv("/home/ec2-user/project/data/dog_test.tsv", sep="\t")

# CLIP 모델 로드
device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model = clip.load("ViT-B/32", device=device)

# 벡터 추출
final_vec = build_dog_vector(df, model=None, clip_model=clip_model)

# 출력 확인
print("✅ 최종 벡터 shape:", final_vec.shape)
print("🎯 첫 번째 강아지 통합 벡터 일부:", final_vec[0][:10])  # 앞 10차원만 확인

# 벡터 저장
os.makedirs("output", exist_ok=True)
np.save("output/dog_total_vector.npy", final_vec.astype(np.float32))
print("💾 저장 완료: output/dog_total_vector.npy")
