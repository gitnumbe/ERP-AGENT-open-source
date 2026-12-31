"""轻量 ERP HTTP 服务。

数据来自 evals/business 的冻结用例，请求转发到 evals.business.fixture.ERP，
这样本地和 compose 不必连接真实 Java ERP。
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from evals.business.dataset import cases, extended_cases
from evals.business.fixture import ERP


def build_case() -> dict:
    """合并冻结用例里的零件、供应商和库存，按 id 去重。"""
    merged = {"parts": [], "suppliers": [], "inventory": [], "orders": []}
    seen: set[tuple[str, int]] = set()
    for case in list(cases()) + list(extended_cases()):
        fixtures = case.get("fixtures") or {}
        for key in ("parts", "suppliers", "inventory"):
            for row in fixtures.get(key) or []:
                identity = (key, int(row.get("id", -1)))
                if identity in seen:
                    continue
                seen.add(identity)
                merged[key].append(row)
    return {"fixtures": merged}


def build_demo_case() -> dict:
    """面向公网演示环境的完整中文采购业务数据（6 供应商、12 零件、12 库存含 3 预警、8 历史订单）。"""
    suppliers = [
        {"id": 201, "supplierCode": "SUP-201", "name": "博世汽车部件", "contactPerson": "张伟", "phone": "021-60881001", "email": "sales@bosch-demo.cn", "address": "上海市浦东新区金桥路88号", "creditRating": "A", "status": 1},
        {"id": 202, "supplierCode": "SUP-202", "name": "电装中国", "contactPerson": "李娜", "phone": "020-38291002", "email": "order@denso-demo.cn", "address": "广州市黄埔区科学大道16号", "creditRating": "A", "status": 1},
        {"id": 203, "supplierCode": "SUP-203", "name": "宁德精工", "contactPerson": "王强", "phone": "0593-2281003", "email": "biz@ndjg-demo.cn", "address": "福建省宁德市东侨开发区9号", "creditRating": "B", "status": 1},
        {"id": 204, "supplierCode": "SUP-204", "name": "华域制动科技", "contactPerson": "陈芳", "phone": "021-54991004", "email": "supply@hybrake-demo.cn", "address": "上海市嘉定区安亭镇128号", "creditRating": "A", "status": 1},
        {"id": 205, "supplierCode": "SUP-205", "name": "福耀光学配件", "contactPerson": "刘洋", "phone": "0591-85381005", "email": "sales@fuyao-demo.cn", "address": "福建省福清市宏路镇33号", "creditRating": "B", "status": 1},
        {"id": 206, "supplierCode": "SUP-206", "name": "江铃铸造厂", "contactPerson": "赵敏", "phone": "0791-85231006", "email": "legacy@jlcast-demo.cn", "address": "江西省南昌市青云谱区77号", "creditRating": "C", "status": 0},
    ]
    parts = [
        {"id": 101, "partCode": "BRK-101", "name": "前制动片总成", "model": "BP-240A", "specification": "陶瓷低噪", "unit": "套", "purchasePrice": 185.0, "suggestedRetailPrice": 280.0, "stockWarningValue": 30, "supplierId": 201, "category": "制动系统", "description": "适配主流B级轿车前轮"},
        {"id": 102, "partCode": "BRK-102", "name": "通风制动盘", "model": "BD-300V", "specification": "300mm高碳", "unit": "片", "purchasePrice": 260.0, "suggestedRetailPrice": 390.0, "stockWarningValue": 25, "supplierId": 204, "category": "制动系统", "description": "高碳合金抗热衰减"},
        {"id": 103, "partCode": "BRK-103", "name": "后制动片总成", "model": "BP-180R", "specification": "半金属耐磨", "unit": "套", "purchasePrice": 135.0, "suggestedRetailPrice": 210.0, "stockWarningValue": 30, "supplierId": 204, "category": "制动系统", "description": "后轮标准制动片"},
        {"id": 104, "partCode": "FLT-104", "name": "机油滤清器", "model": "OF-902", "specification": "全合成专用", "unit": "个", "purchasePrice": 32.0, "suggestedRetailPrice": 58.0, "stockWarningValue": 80, "supplierId": 201, "category": "滤清系统", "description": "一万公里长效过滤"},
        {"id": 105, "partCode": "FLT-105", "name": "空气滤清器", "model": "AF-510", "specification": "双层复合", "unit": "个", "purchasePrice": 45.0, "suggestedRetailPrice": 79.0, "stockWarningValue": 60, "supplierId": 202, "category": "滤清系统", "description": "高容尘进气过滤"},
        {"id": 106, "partCode": "FLT-106", "name": "空调滤清器", "model": "CF-320PM", "specification": "活性炭PM2.5", "unit": "个", "purchasePrice": 38.0, "suggestedRetailPrice": 68.0, "stockWarningValue": 50, "supplierId": 202, "category": "滤清系统", "description": "除味抗菌座舱滤芯"},
        {"id": 107, "partCode": "IGN-107", "name": "铱金火花塞", "model": "SP-IR6", "specification": "0.8mm电极", "unit": "支", "purchasePrice": 52.0, "suggestedRetailPrice": 88.0, "stockWarningValue": 100, "supplierId": 202, "category": "点火系统", "description": "耐高温长寿命点火"},
        {"id": 108, "partCode": "IGN-108", "name": "独立点火线圈", "model": "IC-440", "specification": "12V高能", "unit": "个", "purchasePrice": 148.0, "suggestedRetailPrice": 230.0, "stockWarningValue": 40, "supplierId": 201, "category": "点火系统", "description": "直插式稳定高压输出"},
        {"id": 109, "partCode": "ELC-109", "name": "轮速传感器", "model": "WS-205", "specification": "ABS霍尔式", "unit": "个", "purchasePrice": 92.0, "suggestedRetailPrice": 150.0, "stockWarningValue": 35, "supplierId": 203, "category": "电气系统", "description": "IP67防水接头"},
        {"id": 110, "partCode": "ELC-110", "name": "雨量光线传感器", "model": "RL-880", "specification": "光学集成", "unit": "个", "purchasePrice": 165.0, "suggestedRetailPrice": 265.0, "stockWarningValue": 20, "supplierId": 205, "category": "电气系统", "description": "前挡玻璃贴合模块"},
        {"id": 111, "partCode": "DRV-111", "name": "半轴球笼防尘套", "model": "CV-115", "specification": "氟橡胶", "unit": "套", "purchasePrice": 68.0, "suggestedRetailPrice": 115.0, "stockWarningValue": 30, "supplierId": 203, "category": "传动系统", "description": "耐油抗老化"},
        {"id": 112, "partCode": "DRV-112", "name": "飞轮壳铸件毛坯", "model": "FW-300C", "specification": "HT250灰铸铁", "unit": "件", "purchasePrice": 310.0, "suggestedRetailPrice": 460.0, "stockWarningValue": 15, "supplierId": 206, "category": "传动系统", "description": "停合作供应商遗留SKU"},
    ]
    inventory_specs = [
        (301, 101, 18, 30, "A区-01"),   # 预警
        (302, 102, 42, 25, "A区-02"),
        (303, 103, 55, 30, "A区-03"),
        (304, 104, 160, 80, "B区-01"),
        (305, 105, 45, 60, "B区-02"),   # 预警
        (306, 106, 92, 50, "B区-03"),
        (307, 107, 210, 100, "C区-01"),
        (308, 108, 64, 40, "C区-02"),
        (309, 109, 12, 35, "D区-01"),   # 预警
        (310, 110, 38, 20, "D区-02"),
        (311, 111, 48, 30, "E区-01"),
        (312, 112, 20, 15, "E区-02"),
    ]
    part_map = {p["id"]: p for p in parts}
    inventory = [
        {
            "id": inv_id,
            "partId": part_id,
            "currentQuantity": qty,
            "safetyStock": safety,
            "warehouseLocation": loc,
            "partDetail": dict(part_map[part_id]),
        }
        for inv_id, part_id, qty, safety, loc in inventory_specs
    ]
    orders = [
        {
            "id": 7001, "orderNumber": "PO20261105001", "status": 4, "orderTime": "2026-11-05 10:15:00",
            "totalAmount": 11570.0, "remark": "11月制动件常规补货",
            "orderDetail": [
                {"partId": 101, "quantity": 30, "unitPrice": 185.0, "remark": "前制动片"},
                {"partId": 102, "quantity": 20, "unitPrice": 260.0, "remark": "通风盘"},
                {"partId": 104, "quantity": 25, "unitPrice": 32.0, "remark": "机滤配套"},
            ],
        },
        {
            "id": 7002, "orderNumber": "PO20261112002", "status": 4, "orderTime": "2026-11-12 14:30:00",
            "totalAmount": 7860.0, "remark": "11月滤芯与火花塞批量采购",
            "orderDetail": [
                {"partId": 105, "quantity": 60, "unitPrice": 45.0, "remark": "空滤"},
                {"partId": 107, "quantity": 90, "unitPrice": 52.0, "remark": "火花塞"},
                {"partId": 106, "quantity": 12, "unitPrice": 38.0, "remark": "空滤补差"},
            ],
        },
        {
            "id": 7003, "orderNumber": "PO20261120003", "status": 3, "orderTime": "2026-11-20 09:20:00",
            "totalAmount": 8880.0, "remark": "点火线圈与制动盘备货",
            "orderDetail": [
                {"partId": 108, "quantity": 30, "unitPrice": 148.0, "remark": "点火线圈"},
                {"partId": 102, "quantity": 17, "unitPrice": 260.0, "remark": "高碳制动盘"},
            ],
        },
        {
            "id": 7004, "orderNumber": "PO20261128004", "status": 3, "orderTime": "2026-11-28 16:05:00",
            "totalAmount": 5460.0, "remark": "传感器季度采购",
            "orderDetail": [
                {"partId": 109, "quantity": 30, "unitPrice": 92.0, "remark": "轮速传感器"},
                {"partId": 103, "quantity": 20, "unitPrice": 135.0, "remark": "后制动片"},
            ],
        },
        {
            "id": 7005, "orderNumber": "PO20261204005", "status": 2, "orderTime": "2026-12-04 11:00:00",
            "totalAmount": 6340.0, "remark": "光学传感器与防尘套",
            "orderDetail": [
                {"partId": 110, "quantity": 26, "unitPrice": 165.0, "remark": "雨量传感器"},
                {"partId": 111, "quantity": 30, "unitPrice": 68.0, "remark": "防尘套"},
            ],
        },
        {
            "id": 7006, "orderNumber": "PO20261211006", "status": 1, "orderTime": "2026-12-11 15:40:00",
            "totalAmount": 9250.0, "remark": "年底保养件预采购",
            "orderDetail": [
                {"partId": 101, "quantity": 25, "unitPrice": 185.0, "remark": "前制动片"},
                {"partId": 104, "quantity": 80, "unitPrice": 32.0, "remark": "机油滤芯"},
                {"partId": 105, "quantity": 46, "unitPrice": 45.0, "remark": "空气滤芯"},
            ],
        },
        {
            "id": 7007, "orderNumber": "PO20261218007", "status": 1, "orderTime": "2026-12-18 10:05:00",
            "totalAmount": 4960.0, "remark": "传动与电气安全库存补齐",
            "orderDetail": [
                {"partId": 112, "quantity": 10, "unitPrice": 310.0, "remark": "最后一批毛坯"},
                {"partId": 109, "quantity": 20, "unitPrice": 92.0, "remark": "轮速传感器"},
            ],
        },
        {
            "id": 7008, "orderNumber": "PO20261226008", "status": 0, "orderTime": "2026-12-26 17:10:00",
            "totalAmount": 5990.0, "remark": "待审批跨年备货单",
            "orderDetail": [
                {"partId": 108, "quantity": 15, "unitPrice": 148.0, "remark": "点火线圈"},
                {"partId": 106, "quantity": 55, "unitPrice": 38.0, "remark": "空调滤芯"},
                {"partId": 107, "quantity": 32, "unitPrice": 52.0, "remark": "火花塞"},
            ],
        },
    ]
    return {"fixtures": {"suppliers": suppliers, "parts": parts, "inventory": inventory, "orders": orders}}


class FullMockERP(ERP):
    """在评测 fixture 之上补齐真实筛选、统计、盘点与完整读写接口。"""

    def __init__(self, case: dict):
        super().__init__(case)
        import copy
        from datetime import datetime as _dt

        self._copy = copy
        self._dt = _dt
        self.orders = copy.deepcopy(case.get("fixtures", {}).get("orders", []))

    def _date_in_range(self, raw_ts: str, start_date: str | None, end_date: str | None) -> bool:
        if not start_date and not end_date:
            return True
        day = str(raw_ts or "")[:10]
        if start_date and day < str(start_date)[:10]:
            return False
        if end_date and day > str(end_date)[:10]:
            return False
        return True

    def _paginate(self, rows: list, params: dict) -> dict:
        current = max(1, int(params.get("current") or 1))
        size = max(1, int(params.get("size") or 10))
        total = len(rows)
        pages = max(1, (total + size - 1) // size)
        start = (current - 1) * size
        return {
            "records": rows[start : start + size],
            "total": total,
            "current": current,
            "size": size,
            "pages": pages,
        }

    def _next_id(self, rows: list, floor: int) -> int:
        return max((int(r.get("id", floor - 1)) for r in rows), default=floor - 1) + 1

    async def get(self, path, params=None, **kwargs):
        params = params or {}
        self.events.append({"method": "GET", "path": path, "params": params, "phase": self.phase})

        # --- Suppliers ---
        if path.startswith("/api/suppliers/"):
            rows = self._copy.deepcopy(self.data.get("suppliers", []))
            if "/get/" in path:
                sid = int(path.rsplit("/", 1)[1])
                item = next((r for r in rows if int(r.get("id", -1)) == sid), None)
                return self.answer(item, 200 if item else 404, "success" if item else "not found")
            if params.get("name"):
                kw = str(params["name"])
                rows = [r for r in rows if kw in str(r.get("name", ""))]
            if params.get("status") is not None and str(params.get("status")) != "":
                st = int(params["status"])
                rows = [r for r in rows if int(r.get("status", -1)) == st]
            if params.get("creditRating"):
                cr = str(params["creditRating"]).strip().upper()
                rows = [r for r in rows if str(r.get("creditRating", "")).upper() == cr]
            if path.endswith("/search"):
                return self.answer(rows)
            if path.endswith("/page"):
                return self.answer(self._paginate(rows, params))

        # --- Parts ---
        if path.startswith("/api/parts/"):
            rows = self._copy.deepcopy(self.data.get("parts", []))
            if "/get/" in path:
                pid = int(path.rsplit("/", 1)[1])
                item = next((r for r in rows if int(r.get("id", -1)) == pid), None)
                return self.answer(item, 200 if item else 404, "success" if item else "not found")
            if "/supplier/" in path:
                sid = int(path.rsplit("/", 1)[1])
                return self.answer([r for r in rows if int(r.get("supplierId", -1)) == sid])
            if params.get("name"):
                kw = str(params["name"])
                rows = [r for r in rows if kw in str(r.get("name", ""))]
            if params.get("category"):
                cat = str(params["category"])
                rows = [r for r in rows if cat in str(r.get("category", ""))]
            if params.get("supplierId") is not None and str(params.get("supplierId")) != "":
                sid = int(params["supplierId"])
                rows = [r for r in rows if int(r.get("supplierId", -1)) == sid]
            if path.endswith("/search"):
                return self.answer(rows)
            if path.endswith("/page"):
                return self.answer(self._paginate(rows, params))

        # --- Inventory ---
        if path.startswith("/api/inventory/"):
            part_map = {int(p["id"]): p for p in self.data.get("parts", [])}
            rows = []
            for r in self.data.get("inventory", []):
                item = self._copy.deepcopy(r)
                if not item.get("partDetail") and int(item.get("partId", -1)) in part_map:
                    item["partDetail"] = self._copy.deepcopy(part_map[int(item["partId"])])
                rows.append(item)
            if "/get/" in path:
                iid = int(path.rsplit("/", 1)[1])
                item = next((r for r in rows if int(r.get("id", -1)) == iid), None)
                return self.answer(item, 200 if item else 404, "success" if item else "not found")
            if path.endswith("/warning"):
                return self.answer([r for r in rows if r.get("currentQuantity", 0) < r.get("safetyStock", 0)])
            if path.endswith("/check"):
                warnings = [r for r in rows if r.get("currentQuantity", 0) < r.get("safetyStock", 0)]
                total_qty = sum(int(r.get("currentQuantity", 0)) for r in rows)
                total_val = round(
                    sum(
                        float(r.get("currentQuantity", 0))
                        * float((r.get("partDetail") or {}).get("purchasePrice", 0))
                        for r in rows
                    ),
                    2,
                )
                return self.answer({
                    "totalSku": len(rows),
                    "totalQuantity": total_qty,
                    "totalValue": total_val,
                    "warningCount": len(warnings),
                    "healthyCount": len(rows) - len(warnings),
                    "warningItems": warnings,
                })
            part_kw = params.get("partName") or params.get("name")
            if part_kw:
                kw = str(part_kw)
                rows = [r for r in rows if kw in str((r.get("partDetail") or {}).get("name", ""))]
            if params.get("warehouseLocation"):
                loc = str(params["warehouseLocation"])
                rows = [r for r in rows if loc in str(r.get("warehouseLocation", ""))]
            if path.endswith("/page"):
                return self.answer(self._paginate(rows, params))

        # --- Orders ---
        if path.startswith("/api/orders/"):
            part_map = {int(p["id"]): p for p in self.data.get("parts", [])}
            sup_map = {int(s["id"]): s for s in self.data.get("suppliers", [])}
            rows = self._copy.deepcopy(self.orders)
            if "/get/" in path:
                oid = int(path.rsplit("/", 1)[1])
                item = next((r for r in rows if int(r.get("id", -1)) == oid), None)
                return self.answer(item, 200 if item else 404, "success" if item else "not found")
            if params.get("orderNumber"):
                kw = str(params["orderNumber"])
                rows = [r for r in rows if kw in str(r.get("orderNumber", ""))]
            if params.get("status") is not None and str(params.get("status")) != "":
                st = int(params["status"])
                rows = [r for r in rows if int(r.get("status", -1)) == st]
            rows = [
                r for r in rows
                if self._date_in_range(r.get("orderTime", ""), params.get("startDate"), params.get("endDate"))
            ]
            if path.endswith("/page"):
                return self.answer(self._paginate(rows, params))
            if path.endswith("/search-details"):
                kw = str(params.get("partName") or "")
                details = []
                for order in rows:
                    for d in order.get("orderDetail") or []:
                        pid = int(d.get("partId", -1))
                        part = part_map.get(pid, {})
                        sup = sup_map.get(int(part.get("supplierId", -1)), {})
                        pname = str(part.get("name", ""))
                        if kw and kw not in pname:
                            continue
                        qty = int(d.get("quantity", 0))
                        price = float(d.get("unitPrice", 0))
                        details.append({
                            "orderId": order.get("id"),
                            "orderNumber": order.get("orderNumber"),
                            "orderTime": order.get("orderTime"),
                            "orderStatus": order.get("status"),
                            "partId": pid,
                            "partName": pname,
                            "partCode": part.get("partCode", ""),
                            "supplierId": sup.get("id"),
                            "supplierName": sup.get("name", ""),
                            "quantity": qty,
                            "unitPrice": price,
                            "lineAmount": round(qty * price, 2),
                            "remark": d.get("remark", ""),
                        })
                return self.answer(details)
            if path.endswith("/statistics"):
                status_counts: dict[str, int] = {}
                supplier_spend: dict[str, float] = {}
                total_amount = 0.0
                for order in rows:
                    st_key = str(order.get("status", 0))
                    status_counts[st_key] = status_counts.get(st_key, 0) + 1
                    amt = float(order.get("totalAmount", 0))
                    total_amount += amt
                    for d in order.get("orderDetail") or []:
                        part = part_map.get(int(d.get("partId", -1)), {})
                        sup = sup_map.get(int(part.get("supplierId", -1)), {})
                        sname = sup.get("name", "未知供应商")
                        supplier_spend[sname] = round(
                            supplier_spend.get(sname, 0.0)
                            + float(d.get("quantity", 0)) * float(d.get("unitPrice", 0)),
                            2,
                        )
                total_orders = len(rows)
                return self.answer({
                    "totalOrders": total_orders,
                    "totalAmount": round(total_amount, 2),
                    "avgOrderAmount": round(total_amount / total_orders, 2) if total_orders else 0.0,
                    "statusCounts": status_counts,
                    "supplierSpend": supplier_spend,
                })

        return await super().get(path, params=params, **kwargs)

    async def post(self, path, json_data=None, params=None, **kwargs):
        params = params or {}
        data = json_data or {}
        self.events.append({"method": "POST", "path": path, "data": json_data, "params": params, "phase": self.phase})

        if path == "/api/orders/create":
            order = self._copy.deepcopy(data)
            order["id"] = self._next_id(self.orders, 7001)
            order.setdefault("orderTime", self._dt.now().strftime("%Y-%m-%d %H:%M:%S"))
            order.setdefault("status", 0)
            if not order.get("totalAmount") and order.get("orderDetail"):
                order["totalAmount"] = round(
                    sum(float(d.get("quantity", 0)) * float(d.get("unitPrice", 0)) for d in order["orderDetail"]),
                    2,
                )
            self.orders.append(order)
            return self.answer(order)

        if path == "/api/suppliers/create":
            sup = self._copy.deepcopy(data)
            sup["id"] = self._next_id(self.data.setdefault("suppliers", []), 201)
            self.data["suppliers"].append(sup)
            return self.answer(sup)

        if path == "/api/parts/create":
            part = self._copy.deepcopy(data)
            part["id"] = self._next_id(self.data.setdefault("parts", []), 101)
            self.data["parts"].append(part)
            return self.answer(part)

        if path == "/api/inventory/inbound":
            part_id = int(params.get("partId") or data.get("partId") or 0)
            qty = int(params.get("quantity") or data.get("quantity") or 0)
            if qty <= 0:
                return self.answer(None, 400, "quantity must be > 0")
            inv_list = self.data.setdefault("inventory", [])
            item = next((r for r in inv_list if int(r.get("partId", -1)) == part_id), None)
            if item:
                item["currentQuantity"] = int(item.get("currentQuantity", 0)) + qty
                if params.get("warehouseLocation"):
                    item["warehouseLocation"] = params["warehouseLocation"]
                return self.answer(self._copy.deepcopy(item))
            part = next((p for p in self.data.get("parts", []) if int(p.get("id", -1)) == part_id), None)
            new_item = {
                "id": self._next_id(inv_list, 301),
                "partId": part_id,
                "currentQuantity": qty,
                "safetyStock": int((part or {}).get("stockWarningValue", 10)),
                "warehouseLocation": params.get("warehouseLocation") or "A区-01",
                "partDetail": self._copy.deepcopy(part) if part else None,
            }
            inv_list.append(new_item)
            return self.answer(self._copy.deepcopy(new_item))

        if path == "/api/inventory/outbound":
            part_id = int(params.get("partId") or data.get("partId") or 0)
            qty = int(params.get("quantity") or data.get("quantity") or 0)
            if qty <= 0:
                return self.answer(None, 400, "quantity must be > 0")
            inv_list = self.data.setdefault("inventory", [])
            item = next((r for r in inv_list if int(r.get("partId", -1)) == part_id), None)
            if not item:
                return self.answer(None, 404, f"inventory for part {part_id} not found")
            if int(item.get("currentQuantity", 0)) < qty:
                return self.answer(None, 400, "insufficient inventory")
            item["currentQuantity"] = int(item.get("currentQuantity", 0)) - qty
            return self.answer(self._copy.deepcopy(item))

        return await super().post(path, json_data=json_data, params=params, **kwargs)

    async def put(self, path, json_data=None, params=None, **kwargs):
        if path.startswith("/api/orders/update/"):
            oid = int(path.rsplit("/", 1)[1])
            existing = next((r for r in self.orders if int(r.get("id", -1)) == oid), None)
            if not existing:
                return self.answer(None, 404, "order not found")
            existing.update(self._copy.deepcopy(json_data or {}))
            existing["id"] = oid
            return self.answer(self._copy.deepcopy(existing))
        return await super().put(path, json_data=json_data, params=params, **kwargs)

    async def patch(self, path, params=None, **kwargs):
        params = params or {}
        if path.startswith("/api/orders/update-status/"):
            oid = int(path.rsplit("/", 1)[1])
            existing = next((r for r in self.orders if int(r.get("id", -1)) == oid), None)
            if not existing:
                return self.answer(None, 404, "order not found")
            existing["status"] = int(params.get("status", existing.get("status", 0)))
            return self.answer(self._copy.deepcopy(existing))
        if path.startswith("/api/suppliers/update-status/"):
            sid = int(path.rsplit("/", 1)[1])
            existing = next((r for r in self.data.get("suppliers", []) if int(r.get("id", -1)) == sid), None)
            if not existing:
                return self.answer(None, 404, "supplier not found")
            existing["status"] = int(params.get("status", existing.get("status", 1)))
            return self.answer(self._copy.deepcopy(existing))
        return self.answer(None, 501, "Fixture patch endpoint not implemented")


def _coerce_params(raw: dict) -> dict:
    params = {}
    for key, value in raw.items():
        if isinstance(value, list):
            value = value[0] if value else None
        if value is None:
            continue
        if key in {"current", "size", "status", "supplierId", "partId"} and str(value).lstrip("-").isdigit():
            value = int(value)
        params[key] = value
    return params


class MockERPServer:
    def __init__(self, host: str = "0.0.0.0", port: int = 8081, demo_seed: bool | None = None):
        if demo_seed is None:
            demo_seed = os.getenv("MOCK_ERP_DEMO_SEED", "").strip().lower() in {"1", "true", "yes", "on"}
        dataset = build_demo_case() if demo_seed else build_case()
        self.erp = FullMockERP(dataset)
        self._lock = threading.Lock()
        handler = self._handler_class()
        self.httpd = ThreadingHTTPServer((host, port), handler)
        self.httpd.mock = self  # type: ignore[attr-defined]

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        shown = "127.0.0.1" if host in {"0.0.0.0", ""} else host
        return f"http://{shown}:{port}"

    def serve_forever(self) -> None:
        self.httpd.serve_forever()

    def shutdown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def call(self, method: str, path: str, params: dict | None = None, body: dict | None = None) -> dict:
        with self._lock:
            fn = getattr(self.erp, method.lower(), None)
            if fn is None:
                return {"code": 501, "message": f"mock-erp does not implement {method}", "data": None}
            if method.upper() in {"POST", "PUT"}:
                return asyncio.run(fn(path, json_data=body, params=params))
            if method.upper() == "PATCH":
                return asyncio.run(fn(path, params=params or body))
            if method.upper() == "DELETE":
                return asyncio.run(fn(path))
            return asyncio.run(fn(path, params=params))

    def _handler_class(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                self._dispatch("GET")

            def do_POST(self):  # noqa: N802
                self._dispatch("POST")

            def do_PUT(self):  # noqa: N802
                self._dispatch("PUT")

            def do_PATCH(self):  # noqa: N802
                self._dispatch("PATCH")

            def do_DELETE(self):  # noqa: N802
                self._dispatch("DELETE")

            def _dispatch(self, method: str) -> None:
                parsed = urlparse(self.path)
                if parsed.path == "/health":
                    self._send({"status": "ok", "service": "mock-erp"})
                    return
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                body = None
                if raw:
                    try:
                        body = json.loads(raw.decode("utf-8"))
                    except json.JSONDecodeError:
                        self._send({"code": 400, "message": "invalid JSON", "data": None}, 400)
                        return
                params = _coerce_params(parse_qs(parsed.query))
                try:
                    payload = server.call(method, parsed.path, params=params, body=body)
                except Exception as exc:  # fixture 缺口要变成结构化错误，而不是断开连接
                    payload = {"code": 500, "message": f"mock-erp error: {exc}", "data": None}
                self._send(payload)

            def _send(self, payload: dict, status: int = 200) -> None:
                data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, fmt: str, *args) -> None:
                return

        return Handler


def main() -> None:
    host = os.getenv("MOCK_ERP_HOST", "0.0.0.0")
    port = int(os.getenv("MOCK_ERP_PORT", "8081"))
    server = MockERPServer(host, port)
    print(f"mock-erp listening on {host}:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
