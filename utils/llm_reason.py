from openai import OpenAI
import json

client = OpenAI()

def request_reasons(user_traits: list, dogs: list) -> dict:
    """
    입력:
      user_traits: ["외출 적음", ...]
      dogs: [{"dog_id": "D123", "name": "초코", "tags": ["집콕", "순둥이"]}]
    출력:
      {"D123": "문장", "D456": "문장", ...}
    """

    dog_lines = []
    for d in dogs:
        tags = ", ".join(d.get("tags", []))
        dog_lines.append(f'- id: "{d["dog_id"]}", name: "{d["name"]}", tags: "{tags}"')

    prompt = f"""
You are a helpful adoption counselor. Based on the following user traits and dog profiles, write one short matching reason per dog.

User traits:
{chr(10).join(f"- {t}" for t in user_traits)}

Dogs:
{chr(10).join(dog_lines)}

Return the output **only** in strict JSON format like this:
{{
  "reasons": [
    {{"dog_id": "D123", "reason": "이 강아지는 ..."}},
    {{"dog_id": "D456", "reason": "..."}}
  ]
}}
Do not include any markdown formatting or code blocks (no ```json).
"""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3,
        max_tokens=500,
    )

    try:
        content = response.choices[0].message.content.strip()
        parsed = json.loads(content)
        return {int(r["dog_id"]): r["reason"] for r in parsed["reasons"]}
    except Exception as e:
        print("[ERROR] GPT 응답 파싱 실패:", e)
        print("응답 원문:\n", content)
        return {d["dog_id"]: "추천 이유를 생성하지 못했습니다." for d in dogs}
