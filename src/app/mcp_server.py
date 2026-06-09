from __future__ import annotations

import json
import requests
from typing import Any


class ShippingPartnerMCPServer:
    """Mock MCP Server implementing standard JSON-RPC-like interface.
    
    Exposes capabilities (tools) to check shipping weather disruptions.
    """

    def __init__(self) -> None:
        # Tọa độ địa lý của các thành phố phổ biến ở Việt Nam để gọi Open-Meteo API
        self._city_coordinates = {
            "hanoi": (21.0285, 105.8542),
            "haiphong": (20.8449, 106.6881),
            "danang": (16.0544, 108.2022),
            "hochiminh": (10.823, 106.6297),
        }

    def list_tools(self) -> list[dict[str, Any]]:
        """MCP list_tools definition.
        
        Returns schema of exposed tools.
        """
        return [
            {
                "name": "check_weather_disruption",
                "description": (
                    "Kiểm tra tình trạng thời tiết tại một thành phố của Việt Nam (ví dụ: 'Hanoi', 'Ho Chi Minh') "
                    "bằng cách gọi API thời tiết thực tế, nhằm đánh giá xem có rủi ro trễ hạn giao hàng do bão lụt hay không."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "city": {
                            "type": "string",
                            "description": "Tên thành phố không dấu hoặc có dấu (ví dụ: 'Hanoi', 'Hải Phòng', 'Da Nang', 'TP HCM', 'Ho Chi Minh')"
                        }
                    },
                    "required": ["city"]
                }
            }
        ]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """MCP call_tool implementation.
        
        Executes specified tool and returns JSON-RPC compatible response.
        """
        if name != "check_weather_disruption":
            raise ValueError(f"Tool {name} not found on this MCP Server.")

        city_input = str(arguments.get("city", "")).strip()
        if not city_input:
            return {
                "isError": True,
                "content": "city parameter is required."
            }

        # Chuẩn hóa tên thành phố để tra cứu tọa độ
        normalized_city = self._normalize_city_name(city_input)
        lat, lon = self._city_coordinates.get(normalized_city, (16.0544, 108.2022)) # Mặc định lấy Đà Nẵng (miền trung)

        try:
            # Gọi API thời tiết Open-Meteo thực tế
            url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true"
            response = requests.get(url, timeout=5)
            response.raise_for_status()
            weather_data = response.json()
            
            current = weather_data.get("current_weather", {})
            weather_code = current.get("weathercode", 0)
            temp = current.get("temperature", 25.0)
            wind = current.get("windspeed", 0.0)

            # Phân tích mức độ gián đoạn giao hàng dựa trên mã thời tiết WMO
            # WMO Weather Codes >= 61 đại diện cho mưa vừa/to, mưa đá, tuyết hoặc dông bão
            if weather_code >= 61 or wind > 30:
                status = "disrupted"
                detail = f"Thời tiết xấu (WMO Code {weather_code}, Gió {wind} km/h). Gặp mưa lớn hoặc bão nguy hiểm, việc vận chuyển dự kiến bị chậm trễ từ 12 đến 24 giờ."
            else:
                status = "normal"
                detail = f"Thời tiết ổn định (Nhiệt độ {temp}°C, Gió {wind} km/h). Các điều kiện giao hàng hoàn toàn bình thường."

            result = {
                "status": "ok",
                "city": city_input,
                "shipping_status": status,
                "temperature": temp,
                "wind_speed_kmh": wind,
                "wmo_code": weather_code,
                "disruption_detail": detail
            }

            return {
                "isError": False,
                "content": json.dumps(result, ensure_ascii=False)
            }

        except Exception as e:
            # Xử lý lỗi graceful degradation như slide yêu cầu
            return {
                "isError": True,
                "content": f"Failed to connect to weather service: {str(e)}"
            }

    def _normalize_city_name(self, name: str) -> str:
        """Chuẩn hóa tên thành phố đầu vào."""
        name_lower = name.lower()
        if "hà nội" in name_lower or "hanoi" in name_lower:
            return "hanoi"
        if "hải phòng" in name_lower or "haiphong" in name_lower or "hải phong" in name_lower:
            return "haiphong"
        if "đà nẵng" in name_lower or "danang" in name_lower or "đà năng" in name_lower:
            return "danang"
        if "hồ chí minh" in name_lower or "ho chi minh" in name_lower or "hcm" in name_lower or "sài gòn" in name_lower or "saigon" in name_lower:
            return "hochiminh"
        return "danang" # Default fallback
