# utils/dog_processing.py

import os
import pandas as pd
import numpy as np
import torch
import requests
from PIL import Image
from io import BytesIO
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.preprocessing import MultiLabelBinarizer
from datetime import datetime
from tqdm import tqdm
from transformers import BertTokenizer, BertModel

##############################
# 1. 수치형 + 범주형 벡터화
##############################
# 🔹 birth 처리
def clean_birth(birth):
    try:
        b = str(birth).replace("추정", "").strip()
        if len(b) == 4:
            return b + "01"
        return b
    except:
        return np.nan

# 🔹 birth → 개월 수 변환
def birth_to_months(birth_str):
    try:
        birth_dt = datetime.strptime(str(birth_str), "%Y%m")
        today = datetime.today()
        return (today.year - birth_dt.year) * 12 + (today.month - birth_dt.month)
    except:
        return np.nan

# 🔹 weight 보정
def fix_weight(weight):
    try:
        w = float(weight)
        return w / 10 if w > 100 else w
    except:
        return np.nan

# 🔹 temp_period 정규화
def parse_temp_period(x):
    x = str(x).strip()
    if x.isdigit():
        return int(x)
    elif '개월' in x:
        return int(''.join(filter(str.isdigit, x)) or 3) * 30
    elif '1년' in x:
        return 365
    elif x in ['입양까지', '입양 전제 임보', '입양희망']:
        return 999
    else:
        return np.nan

# 🔹 year/month 정제
def clean_year_month(val):
    try:
        if str(val).strip() == "\\N":
            return np.nan
        return int(val)
    except:
        return np.nan

# 🔹 다중 범주형 쉼표 분리
def split_multilabel(val):
    try:
        return [v.strip() for v in str(val).split(',') if v.strip()]
    except:
        return []

# 🔹 전체 벡터 추출 함수
def get_numeric_and_categorical_vector(df):
    df = df.copy()

    # 전처리
    df["birth_clean"] = df["birth"].apply(clean_birth)
    df["birth_in_months"] = df["birth_clean"].apply(birth_to_months)
    df["weight_fixed"] = df["weight"].apply(fix_weight)
    df["temp_period_fixed"] = df["temp_period"].apply(parse_temp_period)
    df["year_fixed"] = df["year"].apply(clean_year_month)
    df["month_fixed"] = df["month"].apply(clean_year_month)

    # -------------------------
    # 수치형 벡터화
    # -------------------------
    numeric_cols = [
        "birth_in_months", "weight_fixed", "temp_period_fixed",
        "year_fixed", "month_fixed", "click"
    ]
    scaler = MinMaxScaler()
    numeric_vector = scaler.fit_transform(df[numeric_cols].fillna(0))

    # -------------------------
    # 단일 범주형 (OneHot)
    # -------------------------
    single_categorical_cols = ["state", "gender", "neuter", "pickup"]
    onehot = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    single_cat_vec = onehot.fit_transform(df[single_categorical_cols].fillna("없음"))

    # -------------------------
    # 다중 범주형 (MultiLabelBinarizer)
    # -------------------------
    mlb_region = MultiLabelBinarizer()
    df["region_list"] = df["region"].apply(split_multilabel)
    region_vec = mlb_region.fit_transform(df["region_list"])

    mlb_house = MultiLabelBinarizer()
    df["house_type_list"] = df["house_type"].apply(split_multilabel)
    house_vec = mlb_house.fit_transform(df["house_type_list"])

    # -------------------------
    # 최종 결합
    # -------------------------
    final_vector = np.hstack([
        numeric_vector,
        single_cat_vec,
        region_vec,
        house_vec
    ])

    return final_vector


##############################
# 2. 태그 멀티핫 벡터화
##############################
def split_tags(tag_str):
    try:
        # 문자열 → 리스트 (ex. '#사람좋아#애교쟁이' → ['사람좋아', '애교쟁이'])
        return [tag.strip("#") for tag in str(tag_str).split('#') if tag]
    except:
        return []

def get_tags_vector(df):
    df = df.copy()

    # 각 row에서 태그 분리
    df["tags_list"] = df["tags"].apply(split_tags)

    # 멀티라벨 바이너라이저 적용
    mlb_tags = MultiLabelBinarizer()
    tags_vec = mlb_tags.fit_transform(df["tags_list"])

    return tags_vec

##############################
# 3. 행동 점수 벡터화
##############################
def get_behavior_score_vector(df):
    df = df.copy()
    
    behavior_cols = [
        "type_1_score", "type_2_score", "type_3_score", "type_4_score", "type_5_score",
        "type_6_score", "type_7_score", "type_8_score", "type_9_score", "type_10_score"
    ]

    # 1. 문자열 → 숫자 (문자 있으면 NaN 처리)
    for col in behavior_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # 2. 0~1 정규화
    behavior_df = df[behavior_cols] / 5.0

    # 3. 결측치(NaN) → -1로 명시적 처리
    behavior_df = behavior_df.fillna(-1)

    return behavior_df.to_numpy()


##############################
# 4. KoBERT 텍스트 임베딩
##############################
def get_text_embedding(df, model, tokenizer, max_len=256):
    df = df.copy()
    
    # 텍스트 컬럼 결합
    text_input = (
        df["personality_detail"].fillna('') + " " +
        df["rescue_story"].fillna('') + " " +
        df["health_etc"].fillna('')
    ).tolist()

    embeddings = []

    model.eval()
    with torch.no_grad():
        for text in tqdm(text_input, desc="KoBERT 임베딩 추출 중"):
            inputs = tokenizer(
                text, return_tensors='pt',
                truncation=True, padding='max_length', max_length=max_len
            )
            outputs = model(**inputs)
            cls_embedding = outputs.last_hidden_state[:, 0, :]  # [CLS] 임베딩 추출
            embeddings.append(cls_embedding.squeeze().numpy())

    return np.stack(embeddings)

##############################
# 5. CLIP 이미지 임베딩
##############################
def get_image_embedding(df, clip_model):
    """
    s_pic01 컬럼을 기반으로 이미지 CLIP 임베딩 추출 (512차원 벡터)

    Args:
        df (pd.DataFrame): 's_pic01' 컬럼을 포함한 데이터프레임
        clip_model (tuple): (model, preprocess) from clip.load()

    Returns:
        pd.DataFrame: (N, 512) shape의 이미지 임베딩 데이터프레임
    """
    model, preprocess = clip_model
    device = "cuda" if torch.cuda.is_available() else "cpu"

    BASE_URL = "https://www.pimfyvirus.com/inday_fileinfo/img/"
    valid_exts = [".jpg", ".jpeg", ".png", ".webp"]

    clip_embeddings = []

    for fname in tqdm(df["s_pic01"], desc="🖼️ CLIP 이미지 임베딩 추출 중"):
        try:
            # 1. null 또는 공백 예외처리
            if pd.isna(fname) or str(fname).strip() == "":
                clip_embeddings.append([0.0] * 512)
                continue

            fname = str(fname).strip()

            # 2. 확장자 확인 및 자동 보정
            ext = os.path.splitext(fname)[1].lower()
            if ext == "":
                fname += ".jpeg"
            elif ext not in valid_exts:
                print(f"⚠️ 허용되지 않은 확장자: {fname}")
                clip_embeddings.append([0.0] * 512)
                continue

            # 3. 이미지 URL 구성
            image_url = BASE_URL + fname

            # 4. 이미지 요청 및 전처리
            response = requests.get(image_url, timeout=5)
            image = Image.open(BytesIO(response.content)).convert("RGB")
            image_input = preprocess(image).unsqueeze(0).to(device)

            # 5. CLIP 임베딩
            with torch.no_grad():
                image_features = model.encode_image(image_input)
            image_features /= image_features.norm(dim=-1, keepdim=True)

            clip_embeddings.append(image_features.squeeze(0).cpu().numpy())

        except Exception as e:
            print(f"❌ {fname} 처리 중 오류: {e}")
            clip_embeddings.append([0.0] * 512)

    # 6. DataFrame으로 반환
    clip_df = pd.DataFrame(clip_embeddings)
    clip_df.columns = [f"clip_dim_{i}" for i in range(512)]

    return clip_df

##############################
# 6. 전체 벡터 합치기
##############################
def build_dog_vector(df, model=None, clip_model=None):
    """
    수치형, 범주형, 태그, 행동점수, 텍스트, 이미지 벡터를 모두 결합하여 최종 벡터 생성

    Args:
        df (pd.DataFrame): 유기견 데이터
        model: KoBERT 등 텍스트 임베딩 모델 (필요시)
        clip_model: (CLIP 모델, preprocess) 튜플

    Returns:
        np.ndarray: shape (N, D)의 통합 벡터
    """
    # 1. 수치형 + 범주형
    num_cat_vec = get_numeric_and_categorical_vector(df)

    # 2. 태그 벡터
    tags_vec = get_tags_vector(df) if 'tags' in df.columns else np.zeros((len(df), 0))

    # 3. 행동 점수
    behavior_vec = get_behavior_score_vector(df)

    # 4. 텍스트 임베딩 (임시: 768차원 0벡터 대체)
    if model is None:
        text_vec = np.zeros((len(df), 768))
    else:
        text_vec = get_text_embedding(df, model)

    # 5. 이미지 임베딩
    img_vec_df = get_image_embedding(df, clip_model)
    img_vec = img_vec_df.to_numpy() if isinstance(img_vec_df, pd.DataFrame) else img_vec_df

    # 6. 최종 결합
    final_vec = np.hstack([
        num_cat_vec,
        tags_vec,
        behavior_vec,
        text_vec,
        img_vec
    ])

    return final_vec

##############################
# 7. 저장 함수
##############################
def save_vector(vector: np.ndarray, out_path: str):
    """
    벡터를 .npy 파일로 저장하고 완료 메시지 출력

    Args:
        vector (np.ndarray): 저장할 벡터
        out_path (str): 저장 경로
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, vector)
    print(f"✅ 저장 완료: {out_path}")
