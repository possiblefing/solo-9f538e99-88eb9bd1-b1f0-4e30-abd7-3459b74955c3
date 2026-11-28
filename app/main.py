"""FastAPI 排障 API。

在 /docs (Swagger UI) 上即可控制本地样例端经 UDP 发包, 调换模板/数据顺序、
重发报文, 并查询分组状态与全局预算。
"""

from __future__ import annotations

import asyncio
import os
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import ipfix, planner
from .manager import IpfixManager
from .planner import MTU_MAX, MTU_MIN, NoSolution, plan_min_mtu
from .receiver import start_udp_receiver
from .sender import SampleSender
from .storage import BodyStore, default_spill_dir

Variant = Literal["A", "B"]


# --------------------------------------------------------------------------- #
# 请求模型
# --------------------------------------------------------------------------- #


class Endpoint(BaseModel):
    src_ip: str = "127.0.0.1"
    src_port: int = Field(ge=1, le=65535)
    observation_domain_id: int = Field(ge=0)
    template_id: int = Field(default=ipfix.DEFAULT_TEMPLATE_ID, ge=256, le=65535)


class TemplateSend(Endpoint):
    variant: Variant


class RecordIn(BaseModel):
    ingress: int = Field(ge=0, le=0xFFFFFFFF)
    egress: int = Field(ge=0, le=0xFFFFFFFF)
    octets: int = Field(ge=0, le=0xFFFFFFFFFFFFFFFF)


class DataSend(Endpoint):
    variant: Variant
    records: list[RecordIn] = Field(default_factory=list)
    count: int = Field(default=1, ge=1, le=20000)
    ingress: int = Field(default=1, ge=0, le=0xFFFFFFFF)
    egress: int = Field(default=2, ge=0, le=0xFFFFFFFF)
    octets: int = Field(default=1000, ge=0, le=0xFFFFFFFFFFFFFFFF)


class ScenarioSend(Endpoint):
    variant: Variant = "A"
    order: Literal["data_first", "template_first"] = "data_first"
    count: int = Field(default=1, ge=1, le=20000)
    ingress: int = 1
    egress: int = 2
    octets: int = 1000
    delay_ms: int = Field(default=200, ge=0, le=60000)


class ResendRequest(BaseModel):
    index: int = Field(description="已发送报文留痕下标, -1 表示最近一份")


class LimitRequest(BaseModel):
    limit_bytes: int = Field(ge=0)


class BatchGroup(BaseModel):
    template_id: int = Field(ge=256, le=65535, description="各组必须互不相同")
    variant: Variant
    record_count: int = Field(ge=1, le=20000)


class MtuPlanRequest(BaseModel):
    groups: list[BatchGroup] = Field(min_length=1, max_length=12)
    max_datagrams: int = Field(ge=1, le=12, description="包数上限")
    # 仅用于换算说明, 不参与最小 MTU 求解
    observation_domain_id: int = Field(default=1, ge=0)


class MtuSendRequest(MtuPlanRequest):
    current_mtu: int = Field(
        default=1500, ge=MTU_MIN, le=MTU_MAX, description="当前 IPv4 路径 MTU"
    )
    src_ip: str = "127.0.0.1"
    src_port: int = Field(ge=1, le=65535)
    ingress: int = Field(default=1, ge=0, le=0xFFFFFFFF)
    egress: int = Field(default=2, ge=0, le=0xFFFFFFFF)
    octets: int = Field(default=1000, ge=0, le=0xFFFFFFFFFFFFFFFF)


# --------------------------------------------------------------------------- #
# 应用装配
# --------------------------------------------------------------------------- #


def create_app(
    manager: IpfixManager | None = None,
    sender: SampleSender | None = None,
    start_udp: bool = True,
) -> FastAPI:
    udp_host = os.getenv("IPFIX_UDP_HOST", "127.0.0.1")
    udp_port = int(os.getenv("IPFIX_UDP_PORT", "4739"))
    limit = int(os.getenv("IPFIX_PENDING_LIMIT", str(128 * 1024)))
    spill_dir = os.getenv("IPFIX_SPILL_DIR", default_spill_dir())
    spill_threshold = int(os.getenv("IPFIX_SPILL_THRESHOLD", "4096"))

    if manager is None:
        store = BodyStore(spill_dir, mem_spill_threshold=spill_threshold)
        manager = IpfixManager(store, limit_bytes=limit)
    if sender is None:
        sender = SampleSender(udp_host, udp_port)
    state: dict[str, object] = {
        "transport": None,
        "spill_dir": spill_dir,
        "udp": (udp_host, udp_port),
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if start_udp:
            transport, _protocol = await start_udp_receiver(
                manager, udp_host, udp_port
            )
            state["transport"] = transport
        try:
            yield
        finally:
            transport = state.get("transport")
            if transport is not None:
                transport.close()  # type: ignore[union-attr]
            sender.close()

    app = FastAPI(
        title="IPFIX 模板迟到排障 / 最小 MTU 规划 API",
        description=(
            "本地样例端经 UDP 发送 IPFIX v10 报文 (支持一报多集合), "
            "演示模板迟到时的待确认/补计、整报去重、全局字节预算超限丢弃, "
            "以及在包数上限内用二分搜索+精确装箱求最小 IPv4 路径 MTU 并按装法整批发送。"
        ),
        version="2.0.0",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------ #
    # 工具
    # ------------------------------------------------------------------ #

    async def _flush() -> None:
        # 让 loopback UDP 报文被事件循环接收并处理完; 短轮询兼顾确定性与延迟
        for _ in range(20):
            await asyncio.sleep(0.01)

    def _records(body: DataSend) -> list[tuple[int, int, int]]:
        if body.records:
            return [(r.ingress, r.egress, r.octets) for r in body.records]
        return [(body.ingress, body.egress, body.octets)] * body.count

    async def _query_or_404(body: Endpoint) -> dict:
        result = await manager.query(
            body.src_ip, body.src_port, body.observation_domain_id, body.template_id
        )
        if result is None:
            raise HTTPException(status_code=404, detail="该分组尚无任何报文")
        return result

    # ------------------------------------------------------------------ #
    # 发包控制 (样例端)
    # ------------------------------------------------------------------ #

    @app.post("/samples/template", tags=["样例发包"])
    async def send_template(body: TemplateSend) -> dict:
        item = sender.send_template(
            variant=body.variant,
            src_ip=body.src_ip,
            src_port=body.src_port,
            observation_domain_id=body.observation_domain_id,
            template_id=body.template_id,
        )
        await _flush()
        return {"sent": item, "group": await _query_or_404(body)}

    @app.post("/samples/data", tags=["样例发包"])
    async def send_data(body: DataSend) -> dict:
        item = sender.send_data(
            records=_records(body),
            variant=body.variant,
            src_ip=body.src_ip,
            src_port=body.src_port,
            observation_domain_id=body.observation_domain_id,
            template_id=body.template_id,
        )
        await _flush()
        result = await manager.query(
            body.src_ip, body.src_port, body.observation_domain_id, body.template_id
        )
        return {"sent": item, "group": result}

    @app.post("/samples/scenario", tags=["样例发包"])
    async def send_scenario(body: ScenarioSend) -> dict:
        records = [(body.ingress, body.egress, body.octets)] * body.count
        sent: list[dict] = []

        def _send_data() -> dict:
            return sender.send_data(
                records=records,
                variant=body.variant,
                src_ip=body.src_ip,
                src_port=body.src_port,
                observation_domain_id=body.observation_domain_id,
                template_id=body.template_id,
                note=f"场景: {body.order}, {body.count} 条记录",
            )

        def _send_template() -> dict:
            return sender.send_template(
                variant=body.variant,
                src_ip=body.src_ip,
                src_port=body.src_port,
                observation_domain_id=body.observation_domain_id,
                template_id=body.template_id,
            )

        if body.order == "data_first":
            sent.append(_send_data())
            await _flush()
            await asyncio.sleep(body.delay_ms / 1000)
            sent.append(_send_template())
        else:
            sent.append(_send_template())
            await _flush()
            await asyncio.sleep(body.delay_ms / 1000)
            sent.append(_send_data())
        await _flush()
        return {"order": body.order, "sent": sent, "group": await _query_or_404(body)}

    @app.post("/samples/resend", tags=["样例发包"])
    async def resend(body: ResendRequest) -> dict:
        try:
            item = sender.resend(body.index)
        except IndexError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        await _flush()
        group = await manager.query(
            item["src_ip"],
            item["src_port"],
            item["observation_domain_id"],
            item["template_id"],
        )
        return {"sent": item, "group": group}

    @app.get("/samples/sent", tags=["样例发包"])
    def list_sent() -> dict:
        return {"count": len(sender.sent), "sent": sender.sent}

    # ------------------------------------------------------------------ #
    # MTU 规划与整批发送
    # ------------------------------------------------------------------ #

    def _group_tuples(body: MtuPlanRequest) -> list[tuple[int, str, int]]:
        return [(g.template_id, g.variant, g.record_count) for g in body.groups]

    def _plan_payload(plan: planner.MtuPlan) -> dict:
        return {
            "required_mtu": plan.required_mtu,
            "mtu_range": [MTU_MIN, MTU_MAX],
            "head_overhead": planner.HEAD_OVERHEAD,
            "max_datagrams": plan.max_datagrams,
            "datagram_count": plan.datagram_count,
            "binary_search_probes": plan.probes,
            "groups": [
                {
                    "template_id": g.template_id,
                    "variant": g.variant,
                    "record_count": g.record_count,
                    "set_len": g.set_len,
                }
                for g in plan.groups
            ],
            "datagrams": [
                {
                    "index": d.index,
                    "template_ids": list(d.template_ids),
                    "set_indices": list(d.set_indices),
                    "ipfix_len": d.udp_payload_len,
                    "ip_total_len": d.ip_total_len,
                }
                for d in plan.datagrams
            ],
        }

    @app.post("/mtu/plan", tags=["MTU 规划与整批发送"])
    def plan_mtu(body: MtuPlanRequest) -> dict:
        """纯计算: 二分搜索求最小可行 IPv4 路径 MTU, 不发包、不逐字节枚举。"""

        try:
            plan = plan_min_mtu(_group_tuples(body), body.max_datagrams)
        except NoSolution as exc:
            raise HTTPException(status_code=422, detail=f"无解: {exc}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"solvable": True, **_plan_payload(plan)}

    @app.post("/mtu/send-batch", tags=["MTU 规划与整批发送"])
    async def send_batch(body: MtuSendRequest) -> dict:
        """先求最小 MTU, 再按当前 MTU 决定: 够用则实发, 不足/超上限则不发。"""

        try:
            plan = plan_min_mtu(_group_tuples(body), body.max_datagrams)
        except NoSolution as exc:
            # 超出 IPv4 上限: 报无解, 不发包
            return {
                "action": "no_solution",
                "sent": False,
                "detail": str(exc),
                "groups": [g.model_dump() for g in body.groups],
            }
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        plan_view = _plan_payload(plan)
        if plan.required_mtu > body.current_mtu:
            # MTU 不足: 只返回所需值, 不发包
            return {
                "action": "mtu_insufficient",
                "sent": False,
                "current_mtu": body.current_mtu,
                **plan_view,
            }

        # 当前 MTU 够用: 按求得的装法经本地样例端实发
        def record_factory(spec: planner.GroupSpec):
            return [
                ipfix.DataRecord(body.ingress, body.egress, body.octets)
            ] * spec.record_count

        datagrams = planner.encode_batch_datagrams(
            plan.groups,
            plan,
            body.observation_domain_id,
            record_factory=record_factory,
            export_time=int(time.time()),
        )
        meta = [
            {
                "ip_total_len": d.ip_total_len,
                "ipfix_len": d.udp_payload_len,
                "template_ids": list(d.template_ids),
            }
            for d in plan.datagrams
        ]
        items = sender.send_batch(
            datagrams=datagrams,
            src_ip=body.src_ip,
            src_port=body.src_port,
            observation_domain_id=body.observation_domain_id,
            datagram_meta=meta,
            note=(
                f"整批 {len(plan.groups)} 组 / {plan.datagram_count} 报, "
                f"min MTU={plan.required_mtu} <= 当前 {body.current_mtu}"
            ),
        )
        await _flush()
        return {
            "action": "sent",
            "sent": True,
            "current_mtu": body.current_mtu,
            **plan_view,
            "sent_datagrams": [
                {
                    "index": idx,
                    "ip_total_len": item["ip_total_len"],
                    "ipfix_len": item["ipfix_len"],
                    "template_ids": item["template_ids"],
                    "bytes": item["bytes"],
                }
                for idx, item in enumerate(items)
            ],
        }

    # ------------------------------------------------------------------ #
    # 查询
    # ------------------------------------------------------------------ #

    @app.post("/groups/query", tags=["查询"])
    async def query_group(body: Endpoint) -> dict:
        return await _query_or_404(body)

    @app.get("/groups", tags=["查询"])
    def list_groups() -> dict:
        return manager.snapshot()

    @app.get("/status", tags=["查询"])
    def status() -> dict:
        return {
            "udp_listen": state["udp"],
            "spill_dir": state["spill_dir"],
            **manager.snapshot(),
        }

    # ------------------------------------------------------------------ #
    # 管理
    # ------------------------------------------------------------------ #

    @app.post("/admin/limit", tags=["管理"])
    async def set_limit(body: LimitRequest) -> dict:
        await manager.set_limit(body.limit_bytes)
        return manager.budget.snapshot()

    @app.post("/admin/reset", tags=["管理"])
    async def reset() -> dict:
        await manager.reset()
        sender.sent.clear()
        return {"reset": True, **manager.snapshot()}

    @app.get("/", include_in_schema=False)
    def root() -> dict:
        return {"docs": "/docs", "openapi": "/openapi.json"}

    return app


app = create_app()
