from __future__ import annotations

import os
import sys
import json
from pathlib import Path

import streamlit as st

# Thêm thư mục src vào sys.path để import các module nội bộ
root_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root_dir / "src"))

from app.graph import ShoppingAssistant
from app.config import Settings


# Cấu hình giao diện Streamlit với phong cách tối giản, hiện đại
st.set_page_config(
    page_title="Shopping Assistant - Multi-Agent AI",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS cho phong cách Glassmorphism và Chat Bubbles cao cấp
st.markdown("""
<style>
    /* CSS cho thanh trượt và giao diện tổng thể */
    .stApp {
        background: radial-gradient(circle at 10% 20%, rgba(90, 92, 106, 0.05) 0%, rgba(32, 35, 47, 0.05) 90%);
        font-family: 'Inter', sans-serif;
    }
    
    /* Thiết kế Glassmorphism cho Sidebar */
    [data-testid="stSidebar"] {
        background-color: rgba(255, 255, 255, 0.02);
        backdrop-filter: blur(10px);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Timeline / Trace Item styling */
    .trace-card {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 8px;
        padding: 12px 16px;
        margin: 8px 0;
        border-left: 4px solid #6366f1;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    }
    .trace-title {
        font-weight: 600;
        color: #818cf8;
        display: flex;
        justify-content: space-between;
        font-size: 0.9rem;
    }
    .trace-time {
        font-size: 0.8rem;
        color: rgba(255, 255, 255, 0.4);
    }
    .trace-body {
        margin-top: 6px;
        font-size: 0.85rem;
        color: rgba(255, 255, 255, 0.85);
    }
    
    /* Badge trạng thái */
    .status-badge {
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .status-ok { background-color: rgba(16, 185, 129, 0.15); color: #34d399; }
    .status-warn { background-color: rgba(245, 158, 11, 0.15); color: #fbbf24; }
    .status-error { background-color: rgba(239, 68, 68, 0.15); color: #f87171; }
</style>
""", unsafe_allow_html=True)


# Khởi tạo instance ShoppingAssistant và lưu trữ trong session state
@st.cache_resource
def load_assistant() -> ShoppingAssistant:
    return ShoppingAssistant()


try:
    assistant = load_assistant()
    settings = assistant.settings
except Exception as e:
    st.error(f"Không thể khởi tạo Shopping Assistant: {e}")
    st.info("Vui lòng kiểm tra lại cấu hình key API trong file `.env`.")
    st.stop()

# Khởi tạo lịch sử hội thoại trong session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_trace" not in st.session_state:
    st.session_state.last_trace = None

# --- SIDEBAR: Cấu hình và MCP Demo ---
with st.sidebar:
    st.image("https://img.icons8.com/clouds/150/shopping-bag.png", width=100)
    st.title("Hệ Thống Multi-Agent")
    st.write("Giải pháp trợ lý mua sắm thông minh sử dụng LangGraph & MCP.")
    
    st.subheader("⚙️ Cấu Hình Mô Hình")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Nhà cung cấp", settings.provider.upper())
    with col2:
        st.metric("Mô hình", settings.model)
    st.caption(f"Nhiệt độ (Temperature): `{settings.temperature}`")
    
    st.divider()

    # --- Live MCP Tool demo inside Streamlit ---
    st.subheader("🌐 Demo Chuẩn MCP")
    st.write("Kiểm tra thời tiết vận chuyển thực tế qua máy chủ MCP đối tác:")
    
    selected_city = st.selectbox(
        "Chọn thành phố giao hàng:",
        ["Hà Nội", "Hồ Chí Minh", "Đà Nẵng", "Hải Phòng"],
        index=0
    )
    
    if st.button("🔌 Gọi MCP Weather Tool"):
        with st.spinner("Đang gửi yêu cầu MCP qua API Open-Meteo..."):
            try:
                # Gọi trực tiếp tool check_weather_disruption từ mcp_tools thông qua client
                mcp_tool = next((t for t in assistant.mcp_tools if t.name == "check_weather_disruption"), None)
                if mcp_tool:
                    mcp_res_json = mcp_tool.invoke({"city": selected_city})
                    mcp_res = json.loads(mcp_res_json)
                    
                    st.success("Nhận kết quả từ MCP Server thành công!")
                    status = mcp_res.get("shipping_status", "normal")
                    if status == "disrupted":
                        st.warning(f"⚠️ Trạng thái vận chuyển: **Bị gián đoạn**")
                    else:
                        st.info(f"✅ Trạng thái vận chuyển: **Bình thường**")
                        
                    st.write(f"- **Nhiệt độ:** {mcp_res.get('temperature')}°C")
                    st.write(f"- **Tốc độ gió:** {mcp_res.get('wind_speed_kmh')} km/h")
                    st.write(f"- **Chi tiết:** {mcp_res.get('disruption_detail')}")
                    st.caption("Dữ liệu được lấy trực tiếp từ Open-Meteo API theo chuẩn giao thức Model Context Protocol.")
                else:
                    st.error("Không tìm thấy công cụ MCP check_weather_disruption trong hệ thống.")
            except Exception as ex:
                st.error(f"Lỗi gọi MCP tool: {ex}")

    st.divider()
    
    st.subheader("💡 Câu Hỏi Gợi Ý")
    examples = [
        "Chính sách hoàn trả hàng ra sao?",
        "Đơn hàng 1971 bao giờ được giao?",
        "Đơn hàng 1971 có được hoàn trả không?",
        "Thời tiết Hà Nội hôm nay có làm chậm giao hàng không?",
        "Voucher của tôi còn dùng được không?"
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True, key=f"ex_{ex}"):
            # Mô phỏng việc nhập câu hỏi
            st.session_state.prompt_input = ex
            
    st.divider()
    if st.button("🧹 Xóa Lịch Sử Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_trace = None
        st.rerun()

# --- MAIN GIAO DIỆN ---
st.title("🛒 Trợ Lý Mua Sắm Online (Multi-Agent)")
st.write("Hệ thống chia nhỏ nghiệp vụ cho **Supervisor Agent** kết hợp với **RAG Policy Worker** và **Data Lookup Worker** để giải quyết các truy vấn khách hàng phức tạp.")

# Phân chia màn hình thành 2 cột: Cột trái hiển thị Chat, Cột phải hiển thị Trace Logs (Observability)
chat_col, trace_col = st.columns([3, 2], gap="large")

with chat_col:
    st.subheader("💬 Hội Thoại")
    
    # Hiển thị các tin nhắn cũ
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            
    # Xử lý câu hỏi gợi ý khi click từ Sidebar
    prompt = None
    if "prompt_input" in st.session_state and st.session_state.prompt_input:
        prompt = st.session_state.prompt_input
        st.session_state.prompt_input = None # reset sau khi lấy
        
    # Nếu không có câu hỏi gợi ý, lấy từ ô chat input của người dùng
    user_input = st.chat_input("Hãy nhập câu hỏi về đơn hàng hoặc chính sách đổi trả...")
    if user_input:
        prompt = user_input
        
    if prompt:
        # Hiển thị câu hỏi của user lên khung chat
        with st.chat_message("user"):
            st.write(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Gọi Agent xử lý
        with st.chat_message("assistant"):
            with st.spinner("Các Agent đang phối hợp suy luận..."):
                try:
                    res = assistant.ask(prompt)
                    final_answer = res["final_answer"]
                    
                    st.write(final_answer)
                    st.session_state.messages.append({"role": "assistant", "content": final_answer})
                    
                    # Lưu lại trace logs của lượt chạy này để hiển thị ở cột bên phải
                    st.session_state.last_trace = {
                        "question": prompt,
                        "trace": res["trace"],
                        "route": res["route"],
                        "error": res.get("error"),
                        "total_latency_ms": res.get("total_latency_ms", 0)
                    }
                    st.rerun()
                except Exception as ex:
                    st.error(f"Đã xảy ra lỗi trong quá trình xử lý đồ thị: {ex}")

# Cột hiển thị Observability & Tracing (Đúng tinh thần Day 09 Slide)
with trace_col:
    st.subheader("🔍 Nhật Ký Hoạt Động (Trace Logs)")
    
    if st.session_state.last_trace:
        lt = st.session_state.last_trace
        st.info(f"**Câu hỏi:** {lt['question']}")
        
        # Hiển thị tổng độ trễ đồ thị
        if lt.get("total_latency_ms"):
            st.metric("⏱️ Tổng thời gian phản hồi (Total Latency)", f"{lt['total_latency_ms']} ms")
            
        # Hiển thị quyết định định tuyến của Supervisor
        st.markdown("### 🔀 Kết Quả Định Tuyến (Supervisor Route)")
        route = lt["route"]
        col_r1, col_r2, col_r3 = st.columns(3)
        with col_r1:
            st.metric("Trạng thái", route.get("status", "ok").upper())
        with col_r2:
            st.metric("Đọc chính sách", "CÓ" if route.get("needs_policy") else "KHÔNG")
        with col_r3:
            st.metric("Tra cứu dữ liệu", "CÓ" if route.get("needs_data") else "KHÔNG")
            
        if route.get("clarification_question"):
            st.warning(f"**Câu hỏi làm rõ:** {route.get('clarification_question')}")
            
        # Hiển thị lỗi hệ thống nếu có (Graceful degradation)
        if lt.get("error"):
            st.markdown(f"""
            <div class="trace-card" style="border-left-color: #ef4444;">
                <div class="trace-title" style="color: #f87171;">
                    <span>⚠️ LỖI HỆ THỐNG (SYSTEM ERROR)</span>
                </div>
                <div class="trace-body">
                    {lt.get('error')}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("### 🧬 Chuỗi Hoạt Động Của Đồ Thị (LangGraph Trace)")
        
        # Vẽ danh sách các Node đã chạy theo thứ tự thời gian
        for idx, entry in enumerate(lt["trace"]):
            agent_name = entry.get("agent", "unknown").upper()
            action = entry.get("action", "")
            latency = entry.get("latency_ms", 0)
            status = entry.get("status", "ok")
            
            # Chọn màu cho badge trạng thái
            status_class = "status-ok" if status == "ok" else "status-warn"
            if status == "error":
                status_class = "status-error"
                
            badge_html = f'<span class="status-badge {status_class}">{status.upper()}</span>'
            
            # Hiển thị chi tiết từng bước hoạt động của các Agent chuyên biệt
            st.markdown(f"""
            <div class="trace-card">
                <div class="trace-title">
                    <span>⚡ Node {idx+1}: {agent_name} ({action})</span>
                    <span class="trace-time">{latency} ms</span>
                </div>
                <div class="trace-body">
                    <strong>Input:</strong> {entry.get('input_summary')}<br/>
                    <strong>Output:</strong> {entry.get('output_summary')}<br/>
                    <strong>Trạng thái:</strong> {badge_html}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
        st.success("Tất cả các Agent đã hoàn thành nhiệm vụ phối hợp xử lý!")
    else:
        st.write("Chưa có lượt chạy nào. Hãy nhập câu hỏi ở cột bên trái để bắt đầu theo dõi luồng xử lý Agent.")
