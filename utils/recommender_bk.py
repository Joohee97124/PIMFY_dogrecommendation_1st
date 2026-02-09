# utils/recommender.py

import faiss
import torch
import time
import random
import numpy as np
from datetime import datetime
from model.user_tower import UserTower
from utils.user_processing import encode_user_features
'''
#from utils.llm_reason import request_reasons

def _extract_user_traits(user_input_dict):
    """
    네가 쓰는 로직대로 사용자 성향을 간단 리스트로 정규화.
    예시 매핑이니, 실제 설문 키에 맞게 보정해서 써.
    """
    traits = []
    # 예시: 평균 외출 시간
    if user_input_dict.get("avg_out_time_hours", 0) <= 5:
        traits.append("외출 적음")
    else:
        traits.append("외출 많음")

    # 예시: 영유아 자녀
    if user_input_dict.get("has_infants", False):
        traits.append("영유아 자녀 있음")

    # 예시: 청결/예민
    if user_input_dict.get("is_clean_sensitivity", False):
        traits.append("청결·예민 성향")

    # 예시: 외모/애교 선호
    pref = user_input_dict.get("preference")  # "외모" or "애교"
    if pref == "외모":
        traits.append("외모 선호")
    elif pref == "애교":
        traits.append("애교 선호")

    return traits
'''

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
    
    random.shuffle(reasons) # 랜덤값으로 

    return " ".join(reasons[:1])  # 최대 1개 출력

def recommend_dogs(user_input_dict, user_model, faiss_index_path, dog_metadata, k=3, user_id="U123"):
    start = time.time() 
    
    # 1. 유저 입력 → 벡터화
    print(user_input_dict)
    user_vector = encode_user_features(user_input_dict)  # numpy 형태라고 가정
    user_tensor = torch.tensor(user_vector).float().unsqueeze(0)  # shape: (1, dim)

    # 2. 모델 입력 차원 확인
    expected_in = user_model.model[0].in_features  # 첫 Linear의 in_features
    assert user_tensor.shape[1] == expected_in, f"Input dim {user_tensor.shape[1]} != model expected {expected_in}"

    # 3. UserTower 통과 → 임베딩 생성
    user_model.eval()
    with torch.no_grad():
        user_embedding = user_model(user_tensor).numpy()  # shape: (1, dim)

    # 4. 정규화 (Cosine 유사도 기반)
    faiss.normalize_L2(user_embedding)

    # 5. FAISS 인덱스 로드
    index = faiss.read_index(faiss_index_path)

    # 6. top-k 유사도 검색
    # (1). FAISS로 200개 먼저 가져오기
    D_all, I_all = index.search(user_embedding, 200)
    # (2). 무작위 100개 선택
    random_indices = random.sample(range(200), 100)
    D = [[D_all[0][i] for i in random_indices]]
    I = [[I_all[0][i] for i in random_indices]]

    # 7. 결과 구성
    current_year = datetime.now().year
    results = []
    for idx, score in zip(I[0], D[0]):
        dog = dog_metadata[idx]
        dog_id = dog.get("uid", f"D{idx}")
        subject = dog.get("subject", "이름없음")
        img = dog.get("s_pic01", "")

        # 이름/성별/몸무게 파싱
        parts = subject.split("/")
        name = parts[0].strip() if len(parts) > 0 else "이름없음"
        gender = parts[1].strip() if len(parts) > 1 else "정보없음"
        weight = parts[2].strip() if len(parts) > 2 else "정보없음"

        # 행동점수 가져오기
        behavior_scores = {
            f"type_{i}_score": dog.get(f"type_{i}_score", 0) for i in range(1, 11)
        }

        # 나이 가져오기
        year = dog.get("year")
        if year is not None:
            age = current_year - int(year)
        else:
            age = None  # 혹은 "정보없음"

        results.append({
            "dog_id": dog_id,
            #"age": age,
            "age":age_str,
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
    # 추천 이유 추가
    for r in results:
        print("🐶 behavior_scores for", r.get("name", "unknown dog"))
        print(r.get("behavior_scores"))
        r["reason"] = generate_reason_from_scores(user_input_dict, r.get("behavior_scores", {}))

    '''
    # 8. ✅ LLM으로 reason 채우기 (한 번에 요청)
    user_traits = _extract_user_traits(user_input_dict)  # ["외출 적음", ...]
    slim = [{"dog_id": r["dog_id"], "name": r["name"], "tags": r.get("tags", [])} for r in results]
    reasons_by_id = request_reasons(user_traits, slim)   # {"D123":"...", ...}

    for r in results:
        r["reason"] = reasons_by_id.get(r["dog_id"], "사용자 성향과 반려견 특성이 전반적으로 잘 맞습니다.")
    '''

    latency = int((time.time() - start) * 1000)  # 단위: ms

    return {
        "user_id": user_id,
        "model_version": "userTower_0.1/dogTower_0.3",
        "k": k,
        "results": results,
        "latency_ms": latency
    }


from collections import defaultdict
def apply_diversity_penalty(results):
    # 이미 추천된 성별/크기 기록용
    seen = {
        'gender': defaultdict(int), #성별
        'weight_group': defaultdict(int),  # 예: 소형/중형/대형
        'age_group': defaultdict(int), #나이
    }

    # 몸무게 문자열을 소형/중형/대형 그룹으로 분류
    def get_weight_group(weight_str):
        try:
            w = float(weight_str.replace("kg", "").strip())
            if w < 6:
                return "소형"
            elif 6 < w < 15:
                return "중형"
            else:
                return "대형"
        except:
            return "모름"

    def get_age_group(age_val):
        try:
            age = int(age_val)
            if age < 1:
                return "강아지"
            elif age < 8:
                return "성견"
            else:
                return "노견"
        except:
            return "모름"

    # 각 추천 결과에 패널티 적용
    for r in results:
        gender = r['gender']
        weight_group = get_weight_group(r['weight'])
        age_group = get_age_group(r.get('age', 0))

        penalty = 1.0

        # 동일 성별이 이미 등장했으면 감점
        if seen['gender'][gender] > 0:
            penalty *= 0.9

        # 동일 크기 그룹도 감점
        if seen['weight_group'][weight_group] > 0:
            penalty *= 0.9
        
        # 나이 그룹도 감점
        if seen['age_group'][age_group] > 0:
            penalty *= 0.9

        # similarity 점수에 패널티 반영
        r['similarity'] *= penalty

        # 해당 성별/크기/나이 카운트 갱신
        seen['gender'][gender] += 1
        seen['weight_group'][weight_group] += 1
        seen['age_group'][age_group] += 1

    # 감점 반영된 결과를 다시 유사도 기준으로 정렬
    return sorted(results, key=lambda x: -x['similarity'])

def stratified_softmax_sampling(results, final_k=3):
    # stratified 구간 나누기
    top10 = results[:10]
    top30 = results[10:40]
    mid30 = results[40:70]
    rest = results[70:]

    def weighted_sample(group, n):
        if not group:
            return []
        group_scores = np.array([r['similarity'] for r in group])
        group_probs = np.exp(group_scores) / np.sum(np.exp(group_scores))
        indices = np.random.choice(len(group), size=min(n, len(group)), replace=False, p=group_probs)
        return [group[i] for i in indices]

    sampled = []
    sampled += weighted_sample(top10, 1)
    sampled += weighted_sample(top30, 1)
    sampled += weighted_sample(mid30 + rest, 1)

    return sampled

def final_selection_by_size(results, final_k=3, top_n_per_group=20):
    def get_weight_group(weight_str):
        try:
            w = float(weight_str.replace("kg", "").strip())
            if w < 6:
                return "소형"
            elif w < 15:
                return "중형"
            else:
                return "대형"
        except:
            return "모름"

    # 크기 그룹 초기화
    size_groups = {
        "소형": [],
        "중형": [],
        "대형": []
    }

    # 그룹 분리
    for r in results:
        group = get_weight_group(r.get('weight', '0kg'))
        if group in size_groups:
            size_groups[group].append(r)

    # 각 그룹에서 top-N 안에서 최대 2마리 무작위 추출
    candidates = []
    for group_name, dogs in size_groups.items():
        top_n = dogs[:top_n_per_group]
        if top_n:
            sampled = random.sample(top_n, min(2, len(top_n)))
            candidates.extend(sampled)

    if len(candidates) <= final_k:
        return candidates

    # 안전한 softmax 계산 (overflow 방지)
    scores = np.array([r['similarity'] for r in candidates])
    scores -= np.max(scores)  # trick!
    exp_scores = np.exp(scores)
    probs = exp_scores / np.sum(exp_scores)

    indices = np.random.choice(len(candidates), size=final_k, replace=False, p=probs)
    return [candidates[i] for i in indices]

