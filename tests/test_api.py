import os
from dotenv import load_dotenv
from google import genai

# 1. 載入根目錄的 .env 檔
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("❌ 找不到 GEMINI_API_KEY，請檢查 .env 檔名與位置。")
    exit(1)

print("✅ 成功讀取 .env，正在測試連線...")

# 2. 發送簡單測試請求給 Gemini
try:
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents="請只回覆「連線成功！」這四個字。"
    )
    print("🎉 API 回覆：", response.text.strip())
except Exception as e:
    print("❌ 連線失敗，錯誤訊息：", e)