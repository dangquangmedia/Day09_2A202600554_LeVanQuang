from __future__ import annotations


def parse_policy_markdown(markdown_text: str) -> list[dict]:
    """Phân tích tài liệu markdown chính sách thành các chunk theo phân cấp tiêu đề H2 và H3.
    Mỗi chunk giữ thông tin: section_h2, section_h3, citation, và rendered_text.
    """
    lines = markdown_text.splitlines()
    
    current_h2 = ""
    current_h3 = ""
    current_content: list[str] = []
    chunks: list[dict] = []
    
    def save_chunk(h2: str, h3: str, content_lines: list[str]) -> None:
        joined_content = "\n".join(content_lines).strip()
        if not joined_content:
            return
            
        # Xây dựng citation để Response Worker làm evidence
        if h3:
            citation = f"policy_mock_vi.md > {h2} > {h3}"
            rendered_text = f"## {h2}\n### {h3}\n\n{joined_content}"
        else:
            citation = f"policy_mock_vi.md > {h2}"
            rendered_text = f"## {h2}\n\n{joined_content}"
            
        chunks.append({
            "section_h2": h2,
            "section_h3": h3,
            "citation": citation,
            "rendered_text": rendered_text
        })

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("## "):
            # Lưu chunk trước đó nếu có dữ liệu khi chuyển sang H2 mới
            if current_h2:
                save_chunk(current_h2, current_h3, current_content)
            current_h2 = stripped[3:].strip()
            current_h3 = ""
            current_content = []
        elif stripped.startswith("### "):
            # Lưu chunk trước đó nếu có dữ liệu khi chuyển sang H3 mới
            if current_h2:
                save_chunk(current_h2, current_h3, current_content)
            current_h3 = stripped[4:].strip()
            current_content = []
        else:
            # Chỉ thu thập nội dung sau khi đã bắt đầu đi qua tiêu đề H2
            if current_h2:
                current_content.append(line)
                
    # Lưu chunk cuối cùng
    if current_h2:
        save_chunk(current_h2, current_h3, current_content)
        
    return chunks
