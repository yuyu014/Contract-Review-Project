from zhipuai import ZhipuAI
import time

client = ZhipuAI(api_key="b3b35d2b668c4a78aa80e18c60899629.DDtledAId4hhQ4al")

def review_contract(text):
    prompt = f"""
    你是一个资深法务专家。请审核以下合同条款，判断其风险等级（无、低、中、高）。
    如果存在风险，请简述理由。
    条款内容：{text}
    """
    try:
        response = client.chat.completions.create(
            model="glm-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        return response.choices[0].message.content
    except Exception as e:
        print("API报错，正在重试...", e)
        time.sleep(2)
        return review_contract(text)

sample_text = "若乙方逾期交货，需按合同总额的每日百分之十支付违约金。"
print("开始调用大模型进行审核...")
result = review_contract(sample_text)
print("大模型审核结果：\n", result)