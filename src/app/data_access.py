from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any
from langchain_core.tools import tool


class ShoppingDataStore:
    """Student scaffold for mock-data lookup."""

    def __init__(self, json_path: Path) -> None:
        # Kiểm tra file tồn tại
        if not json_path.exists():
            raise FileNotFoundError(f"Mock data file not found at {json_path}")
            
        # Đọc dữ liệu JSON với encoding utf-8
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        self.metadata = data.get("metadata", {})
        customers = data.get("customers", [])
        orders = data.get("orders", [])
        vouchers = data.get("vouchers", [])
        
        # Xây dựng index customer_by_id để lookup nhanh theo ID khách hàng
        self.customer_by_id = {c["customer_id"]: c for c in customers}
        
        # Xây dựng index order_by_id để lookup chi tiết đơn hàng (ép ID về dạng chuỗi)
        self.order_by_id = {str(o["order_id"]): o for o in orders}
        
        # Gom nhóm đơn hàng theo ID khách hàng, sắp xếp theo thời gian tạo (mới nhất lên đầu)
        self.orders_by_customer_id_map = defaultdict(list)
        for o in orders:
            self.orders_by_customer_id_map[o["customer_id"]].append(o)
            
        for cid in self.orders_by_customer_id_map:
            self.orders_by_customer_id_map[cid].sort(key=lambda x: x.get("created_at", ""), reverse=True)
            
        # Gom nhóm voucher theo ID khách hàng
        self.vouchers_by_customer_id_map = defaultdict(list)
        for v in vouchers:
            self.vouchers_by_customer_id_map[v["customer_id"]].append(v)

    def get_customer_by_id(self, customer_id: str) -> dict[str, Any]:
        customer = self.customer_by_id.get(customer_id)
        if customer:
            return {"status": "ok", "customer": customer}
        return {"status": "not_found", "customer_id": customer_id}

    def get_orders_by_customer_id(self, customer_id: str, limit: int = 10) -> dict[str, Any]:
        # Kiểm tra sự tồn tại của khách hàng để xử lý case không tìm thấy
        if customer_id not in self.customer_by_id:
            return {"status": "not_found", "customer_id": customer_id}
            
        orders = self.orders_by_customer_id_map.get(customer_id, [])
        return {"status": "ok", "orders": orders[:limit]}

    def get_order_detail_by_order_id(self, order_id: str) -> dict[str, Any]:
        order = self.order_by_id.get(str(order_id))
        if order:
            return {"status": "ok", "order": order}
        return {"status": "not_found", "order_id": str(order_id)}

    def get_vouchers_by_customer_id(
        self,
        customer_id: str,
        only_active: bool = False,
    ) -> dict[str, Any]:
        # Kiểm tra sự tồn tại của khách hàng
        if customer_id not in self.customer_by_id:
            return {"status": "not_found", "customer_id": customer_id}
            
        vouchers = self.vouchers_by_customer_id_map.get(customer_id, [])
        if only_active:
            vouchers = [v for v in vouchers if v.get("status") == "active"]
            
        return {"status": "ok", "vouchers": vouchers}


def build_data_tools(store: ShoppingDataStore) -> list:
    """Xây dựng và trả về danh sách 4 tools tra cứu dữ liệu sử dụng LangChain @tool decorator."""
    
    @tool
    def get_customer_by_id(customer_id: str) -> str:
        """Tra cứu thông tin khách hàng dựa trên customer_id (ví dụ: 'C001').
        Trả về thông tin chi tiết của khách hàng như tên, hạng thành viên, email, số điện thoại, quota voucher còn lại.
        """
        res = store.get_customer_by_id(customer_id)
        return json.dumps(res, ensure_ascii=False, indent=2)

    @tool
    def get_orders_by_customer_id(customer_id: str, limit: int = 10) -> str:
        """Tra cứu danh sách đơn hàng gần đây của một khách hàng dựa trên customer_id.
        Mặc định giới hạn trả về tối đa 10 đơn hàng gần nhất.
        """
        res = store.get_orders_by_customer_id(customer_id, limit=limit)
        return json.dumps(res, ensure_ascii=False, indent=2)

    @tool
    def get_order_detail_by_order_id(order_id: str) -> str:
        """Tra cứu thông tin chi tiết của một đơn hàng dựa trên order_id (ví dụ: '1971').
        Trả về trạng thái giao hàng, thời gian ước tính (estimated_delivery), hạn chót hoàn trả hàng (eligible_for_return_until), v.v.
        """
        res = store.get_order_detail_by_order_id(order_id)
        return json.dumps(res, ensure_ascii=False, indent=2)

    @tool
    def get_vouchers_by_customer_id(customer_id: str, only_active: bool = False) -> str:
        """Tra cứu danh sách voucher của khách hàng dựa trên customer_id.
        Có thể lọc ra các voucher còn hoạt động/chưa sử dụng bằng cách đặt only_active=True.
        """
        res = store.get_vouchers_by_customer_id(customer_id, only_active=only_active)
        return json.dumps(res, ensure_ascii=False, indent=2)

    return [
        get_customer_by_id,
        get_orders_by_customer_id,
        get_order_detail_by_order_id,
        get_vouchers_by_customer_id,
    ]
