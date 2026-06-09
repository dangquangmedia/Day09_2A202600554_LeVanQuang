from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from app.config import Settings
from provider.custom import build_custom_model
from provider.gemini import build_gemini_model
from provider.ollama import build_ollama_model
from provider.openai import build_openai_model
from provider.openrouter import build_openrouter_model


def get_chat_model(settings: Settings) -> BaseChatModel:
    # 1. Thử gọi DeepSeek (custom provider) đầu tiên
    if settings.custom_llm_api_key and settings.custom_llm_base_url:
        try:
            # Lưu tạm cấu hình hiện tại để khôi phục nếu lỗi
            orig_provider = settings.provider
            orig_model = settings.model
            
            settings.provider = "custom"
            settings.model = settings.custom_llm_model or "deepseek-v4-flash"
            model = build_custom_model(settings)
            
            # Kiểm tra tính khả dụng của API
            model.invoke("ping")
            print(f"-> Successfully connected to DeepSeek API ({settings.model})")
            return model
        except Exception as e:
            # Khôi phục cấu hình gốc nếu kết nối DeepSeek thất bại
            settings.provider = orig_provider
            settings.model = orig_model
            print(f"-> DeepSeek API failed ({e}). Fallback to Gemini...")

    # 2. Thử gọi Gemini (gemini provider) tiếp theo
    if settings.google_api_key:
        try:
            orig_provider = settings.provider
            orig_model = settings.model
            
            settings.provider = "gemini"
            settings.model = "gemini-3.1-flash-lite"
            model = build_gemini_model(settings)
            
            # Kiểm tra tính khả dụng
            model.invoke("ping")
            print("-> Successfully connected to Gemini API (gemini-3.1-flash-lite)")
            return model
        except Exception as e:
            settings.provider = orig_provider
            settings.model = orig_model
            print(f"-> Gemini API failed ({e}). Fallback to OpenAI...")

    # 3. Cuối cùng, fallback về OpenAI bắt buộc dùng model gpt-5.4-mini
    print("-> Using final fallback OpenAI API (gpt-5.4-mini)")
    settings.provider = "openai"
    settings.model = "gpt-5.4-mini"
    return build_openai_model(settings)
