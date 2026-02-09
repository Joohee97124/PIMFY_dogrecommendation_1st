# utils/recommender.py

import faiss
import torch
import time
import random
import numpy as np
from datetime import datetime
from model.user_tower import UserTower
from utils.user_processing import encode_user_features

def parse_user_profile(user_input_dict):
    traits = []

    if user_input_dict.get('away_time') == 0:
        traits.append("외출 적음")
    else:
        traits.append("외출 많음")

    if user_input_dict.get('cleanliness') == 0:
        traits.append("청결 중요")
    else:
        traits.append("무던한 성향")

    if user_input_dict.get('has_pet_experience') == 0:
        traits.append("반려 경험 있음")
    else:
        traits.append("반려 경험 없음")

    if user_input_dict.get('personality_preference') == 0:
        traits.append("집콕 성향")
    else:
        traits.append("활동 성향")

    if user_input_dict.get('training_intent') == 0:
        traits.append("훈련 의욕 높음")
    else:
        traits.append("기본 교육 선호")

    if user_input_dict.get('emotional_type') == 0:
        traits.append("건강 걱정형")
    else:
        traits.append("파손 걱정형")

    if user_input_dict.get('has_pet_already') == 0:
        traits.append("반려동물 있음")
    else:
        traits.append("반려동물 없음")

    if user_input_dict.get('has_young_kids') == 0:
        traits.append("영유아 자녀 있음")
    else:
        traits.append("자녀 없음 또는 10대 이상")

    return traits

def generate_reason_from_scores(user_input_dict, dog_behavior_scores):
    traits = parse_user_profile(user_input_dict)
    reasons = []

    if "외출 적음" in traits and float(dog_behavior_scores.get("type_6_score", 0)) >= 4:
        reasons.append("스킨십을 좋아해 집에서 함께 시간을 많이 보내는 사용자와 정서적으로 잘 어울려요.")

    if "외출 많음" in traits and dog_behavior_scores.get('type_2_score', 0) >= 4:
        reasons.append("산책 적응이 잘 되어 있어 활동적인 라이프스타일에 잘 어울려요.")

    if "청결 중요" in traits and dog_behavior_scores.get('type_1_score', 0) >= 4:
        reasons.append("배변 훈련이 잘 되어 있어 청결을 중요시하는 보호자분에게 적합해요.")

    if "무던한 성향" in traits and dog_behavior_scores.get('type_5_score', 0) >= 4:
        reasons.append("털빠짐이 있지만 청결에 무던한 보호자분에게 잘 맞아요.")

    if "반려동물 있음" in traits and float(dog_behavior_scores.get("type_8_score", 0)) >= 4:
        reasons.append("다른 강아지와도 잘 지낼 수 있는 성격이라 기존 반려동물이 있는 가정에 잘 어울려요.")

    if "반려 경험 없음" in traits and float(dog_behavior_scores.get("type_7_score", 0)) >= 4:
        reasons.append("사람을 좋아하고 순한 성격이라 처음 반려를 시작하는 사용자에게 적합해요.")

    if "집콕 성향" in traits and dog_behavior_scores.get('type_10_score', 0) >= 4:
        reasons.append("외동이 좋아 집콕 생활하는 보호자분과 잘 맞아요.")

    if "활동 성향" in traits and float(dog_behavior_scores.get("type_2_score", 0)) >= 4:
        reasons.append("산책을 좋아하고 활동적인 아이로, 활발한 사용자에게 잘 어울려요.")

    if "훈련 의욕 높음" in traits and dog_behavior_scores.get('type_1_score', 0) <= 2:
        reasons.append("배변 교육이 아직 필요한 아이지만, 훈련에 의욕이 있는 보호자분에게 잘 어울려요.")

    if "기본 교육 선호" in traits and float(dog_behavior_scores.get("type_1_score", 0)) >= 4:
        reasons.append("배변 교육이 잘 되어 있어 깔끔한 생활을 선호하는 사용자에게 안성맞춤이에요.")

    if "파손 걱정형" in traits and dog_behavior_scores.get('type_4_score', 0) <= 2:
        reasons.append("분리불안이 적어 집을 잘 지켜줄 수 있어요.")

    if "건강 걱정형" in traits and float(dog_behavior_scores.get("type_4_score", 0)) <= 2:
        reasons.append("분리불안이 적어 스트레스가 적고 건강 유지에 유리해요.")

    if "자녀 없음 또는 10대 이상" in traits and float(dog_behavior_scores.get("type_3_score", 0)) <= 2:
        reasons.append("짖음이 적어 조용한 환경을 원하는 사용자에게 잘 맞아요.")

    if "영유아 자녀 있음" in traits and dog_behavior_scores.get('type_7_score', 0) >= 4:
        reasons.append("사람을 좋아해 아이가 있는 가정에도 잘 적응할 수 있어요.")

    if not reasons:
        return "사용자의 생활환경과 강아지의 특성이 전반적으로 잘 맞아요."

    random.shuffle(reasons)
    return " ".join(reasons[:1])

def recommend_dogs(user_input_dict, user_model, faiss_index_path, dog_metadata, k=3, user_id="U123"):
    start = time.time()

    # 1. 유저 입력 → 벡터화
    print(user_input_dict)
    user_vector = encode_user_features(user_input_dict)
    user_tensor = torch.tensor(user_vector).float().unsqueeze(0)

    # 2. 모델 입력 차원 확인
    expected_in = user_model.model[0].in_features
    assert user_tensor.shape[1] == expected_in, f"Input dim {user_tensor.shape[1]} != model expected {expected_in}"

    # 3. UserTower 통과 → 임베딩 생성
    user_model.eval()
    with torch.no_grad():
        user_embedding = user_model(user_tensor).numpy()

    # 4. 정규화 (Cosine 유사도 기반)
    faiss.normalize_L2(user_embedding)

    # 5. FAISS 인덱스 로드
    index = faiss.read_index(faiss_index_path)

    # 6. top-k 유사도 검색
    D_all, I_all = index.search(user_embedding, 200)
    random_indices = random.sample(range(200), 100)
    D = [[D_all[0][i] for i in random_indices]]
    I = [[I_all[0][i] for i in random_indices]]

    # 7. 결과 구성
    results = []
    for idx, score in zip(I[0], D[0]):
        dog = dog_metadata[idx]
        dog_id = dog.get("uid", f"D{idx}")
        subject = dog.get("subject", "이름없음")
        img = dog.get("s_pic01", "")

        parts = subject.split("/")
        name = parts[0].strip() if len(parts) > 0 else "이름없음"
        gender = parts[1].strip() if len(parts) > 1 else "정보없음"
        weight = parts[2].strip() if len(parts) > 2 else "정보없음"

        behavior_scores = {
            f"type_{i}_score": dog.get(f"type_{i}_score", 0) for i in range(1, 11)
        }

        # 나이 계산 로직 (들여쓰기 수정 완료)
        age_output = "0"  # 기본값 (프론트에서 '0살'로 보이게 함)
        birth_val = dog.get("birth")
        
        if birth_val and str(birth_val).strip() != "":
            try:
                # 1. 전처리 (숫자만 남기기)
                b_clean = str(birth_val).replace("추정", "").replace("-", "").strip()
                if len(b_clean) == 4:
                    b_clean += "01"
                
                # 2. 개월 수 계산
                birth_dt = datetime.strptime(b_clean[:6], "%Y%m")
                today = datetime.today()
                total_months = (today.year - birth_dt.year) * 12 + (today.month - birth_dt.month)
                
                # 3. 결과값 설정 (프론트엔드에서 뒤에 '살'을 붙이므로 숫자만 전달)
                if total_months >= 12:
                    age_output = str(total_months // 12)  # 예: "3" (프론트에서 3살)
                else:
                    # 12개월 미만인 경우 '0'으로 보내거나, 
                    # 프론트 대응이 가능하다면 '0.5' 혹은 개월수로 보낼 수 있습니다.
                    # 여기서는 일단 정수형 나이인 '0'을 보냅니다.
                    age_output = "0" 
            except:
                age_output = "정보없음"  # 프론트에서 '정보없음살'이 될 수 있으므로 주의
        else:
            age_output = "정보없음"

        results.append({
            "dog_id": dog_id,
            "age": age_output,
            "name": name,
            "gender": gender,
            "weight": weight,
            "tags": dog.get("tags", []),
            "similarity": round(float(score), 4),
            "image_url": f"https://www.pimfyvirus.com/inday_fileinfo/img/{img}",
            "detail_url": f"https://www.pimfyvirus.com/search/01_v/{dog_id}/",
            "behavior_scores": behavior_scores
        })

    results = apply_diversity_penalty(results)
    results = final_selection_by_size(results, final_k=k, top_n_per_group=20)
    
    for r in results:
        r["reason"] = generate_reason_from_scores(user_input_dict, r.get("behavior_scores", {}))

    latency = int((time.time() - start) * 1000)

    return {
        "user_id": user_id,
        "model_version": "userTower_0.1/dogTower_0.3",
        "k": k,
        "results": results,
        "latency_ms": latency
    }

from collections import defaultdict

def apply_diversity_penalty(results):
    seen = {
        'gender': defaultdict(int),
        'weight_group': defaultdict(int),
        'age_group': defaultdict(int),
    }

    def get_weight_group(weight_str):
        try:
            w = float(weight_str.replace("kg", "").strip())
            if w < 6: return "소형"
            elif 6 <= w < 15: return "중형"
            else: return "대형"
        except:
            return "모름"

    def get_age_group(age_str):
        # "X살 Y개월" 형태에서 숫자만 추출하거나 "개월"만 있는 경우 판단
        try:
            if "살" in age_str:
                age = int(age_str.split("살")[0])
                if age < 1: return "강아지"
                elif age < 8: return "성견"
                else: return "노견"
            elif "개월" in age_str:
                return "강아지"
            return "모름"
        except:
            return "모름"

    for r in results:
        gender = r['gender']
        weight_group = get_weight_group(r['weight'])
        age_group = get_age_group(r.get('age', '0'))

        penalty = 1.0
        if seen['gender'][gender] > 0: penalty *= 0.9
        if seen['weight_group'][weight_group] > 0: penalty *= 0.9
        if seen['age_group'][age_group] > 0: penalty *= 0.9

        r['similarity'] *= penalty
        seen['gender'][gender] += 1
        seen['weight_group'][weight_group] += 1
        seen['age_group'][age_group] += 1

    return sorted(results, key=lambda x: -x['similarity'])

def final_selection_by_size(results, final_k=3, top_n_per_group=20):
    def get_weight_group(weight_str):
        try:
            w = float(weight_str.replace("kg", "").strip())
            if w < 6: return "소형"
            elif w < 15: return "중형"
            else: return "대형"
        except:
            return "모름"

    size_groups = {"소형": [], "중형": [], "대형": []}

    for r in results:
        group = get_weight_group(r.get('weight', '0kg'))
        if group in size_groups:
            size_groups[group].append(r)

    candidates = []
    for group_name, dogs in size_groups.items():
        top_n = dogs[:top_n_per_group]
        if top_n:
            sampled = random.sample(top_n, min(2, len(top_n)))
            candidates.extend(sampled)

    if len(candidates) <= final_k:
        return candidates

    scores = np.array([r['similarity'] for r in candidates])
    scores -= np.max(scores)
    exp_scores = np.exp(scores)
    probs = exp_scores / np.sum(exp_scores)

    indices = np.random.choice(len(candidates), size=final_k, replace=False, p=probs)
    return [candidates[i] for i in indices]
