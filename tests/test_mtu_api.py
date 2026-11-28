"""/mtu 规划与整批发送接口的 HTTP 冒烟测试 (直投 sender, 不经过真实 socket)。"""

import socket
from contextlib import asynccontextmanager

import pytest
from httpx import ASGITransport, AsyncClient

from app import ipfix
from app.main import create_app
from app.manager import IpfixManager
from app.sender import SampleSender
from app.storage import BodyStore


class DirectSender(SampleSender):
    def __init__(self, manager: IpfixManager):
        super().__init__("127.0.0.1", 4739)
        self._manager = manager

    def _send(self, payload, src_ip, src_port, kind, note="",
              observation_domain_id=0, template_id=0):
        import asyncio

        loop = asyncio.get_running_loop()
        loop.create_task(
            self._manager.handle_datagram(payload, src_ip, src_port)
        )
        item = {
            "kind": kind,
            "src_ip": src_ip,
            "src_port": src_port,
            "observation_domain_id": observation_domain_id,
            "template_id": template_id,
            "bytes": len(payload),
            "note": note,
            "payload_hex": payload.hex(),
            "sent_at": 0,
        }
        self.sent.append(item)
        if len(self.sent) > 64:
            self.sent = self.sent[-64:]
        return item


@pytest.fixture
async def harness(tmp_path, monkeypatch):
    monkeypatch.setenv("IPFIX_SPILL_DIR", str(tmp_path / "spill"))
    store = BodyStore(tmp_path / "spill", mem_spill_threshold=4096)
    manager = IpfixManager(store, limit_bytes=128 * 1024)
    sender = DirectSender(manager)
    app = create_app(manager=manager, sender=sender, start_udp=False)

    @asynccontextmanager
    async def runner():
        async with app.router.lifespan_context(app):
            transport = ASGITransport(app=app)
            async with AsyncClient(
                transport=transport, base_url="http://test"
            ) as ac:
                yield ac, manager, sender

    async with runner() as value:
        yield value


def _batch(groups, max_datagrams, **extra):
    return {"groups": groups, "max_datagrams": max_datagrams, **extra}


async def test_plan_endpoint_is_pure_calculation(harness):
    client, manager, sender = harness
    resp = await client.post(
        "/mtu/plan",
        json=_batch(
            [
                {"template_id": 256, "variant": "A", "record_count": 1},
                {"template_id": 257, "variant": "B", "record_count": 1},
            ],
            max_datagrams=1,
        ),
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["required_mtu"] == 84
    assert body["datagram_count"] == 1
    assert body["datagrams"][0]["ip_total_len"] == 84
    assert sorted(body["datagrams"][0]["template_ids"]) == [256, 257]
    assert body["binary_search_probes"] <= 20
    # 纯计算: 未发任何报文, 未创建分组
    assert sender.sent == []
    assert manager.snapshot()["group_count"] == 0


async def test_send_batch_when_mtu_sufficient(harness):
    client, manager, sender = harness
    resp = await client.post(
        "/mtu/send-batch",
        json=_batch(
            [
                {"template_id": 256, "variant": "A", "record_count": 2},
                {"template_id": 257, "variant": "B", "record_count": 1},
            ],
            max_datagrams=1,
            current_mtu=1500,
            src_port=5555,
            observation_domain_id=42,
            egress=9,
            octets=100,
        ),
    )
    body = resp.json()
    assert body["action"] == "sent" and body["sent"] is True
    assert body["required_mtu"] <= 1500
    assert len(body["sent_datagrams"]) == 1
    sent = body["sent_datagrams"][0]
    # 集合长度: 4+32=36 与 4+16=20; IP 总长 = 44+56 = 100
    assert sent["ip_total_len"] == 100
    assert sorted(sent["template_ids"]) == [256, 257]

    # 数据已入账 (缺模板 -> 待确认), 留痕含 IP 总长度与模板号
    q256 = await manager.query("127.0.0.1", 5555, 42, 256)
    q257 = await manager.query("127.0.0.1", 5555, 42, 257)
    assert q256["pending_datagrams"] == 1
    assert q257["pending_datagrams"] == 1
    assert sender.sent[0]["ip_total_len"] == 100


async def test_send_batch_blocked_when_mtu_insufficient(harness):
    client, manager, sender = harness
    # 200 条: 集合 3204B, 单报 IP 总长 3248 > 当前 MTU 1500, 且只允许 1 报
    resp = await client.post(
        "/mtu/send-batch",
        json=_batch(
            [{"template_id": 256, "variant": "A", "record_count": 200}],
            max_datagrams=1,
            current_mtu=1500,
            src_port=5555,
        ),
    )
    body = resp.json()
    assert body["action"] == "mtu_insufficient" and body["sent"] is False
    assert body["required_mtu"] == 3248
    # 未发包
    assert sender.sent == []
    assert manager.snapshot()["group_count"] == 0


async def test_send_batch_no_solution_does_not_send(harness):
    client, manager, sender = harness
    huge = (65535 - 44) // 16 + 1  # 单集合就超 IPv4
    resp = await client.post(
        "/mtu/send-batch",
        json=_batch(
            [{"template_id": 256, "variant": "A", "record_count": huge}],
            max_datagrams=1,
            current_mtu=1500,
            src_port=5555,
        ),
    )
    body = resp.json()
    assert body["action"] == "no_solution" and body["sent"] is False
    assert sender.sent == []


async def test_plan_rejects_duplicate_template_id(harness):
    client, _m, _s = harness
    resp = await client.post(
        "/mtu/plan",
        json=_batch(
            [
                {"template_id": 256, "variant": "A", "record_count": 1},
                {"template_id": 256, "variant": "B", "record_count": 1},
            ],
            max_datagrams=1,
        ),
    )
    assert resp.status_code == 422


async def test_send_batch_then_templates_backfill_and_resend_dedup(harness):
    client, manager, sender = harness
    await client.post(
        "/mtu/send-batch",
        json=_batch(
            [
                {"template_id": 256, "variant": "A", "record_count": 1},
                {"template_id": 257, "variant": "B", "record_count": 1},
            ],
            max_datagrams=1,
            current_mtu=1500,
            src_port=5555,
            observation_domain_id=42,
            egress=9,
            octets=100,
        ),
    )
    # 模板到达 -> 两组补计
    await client.post(
        "/samples/template",
        json={
            "src_ip": "127.0.0.1", "src_port": 5555,
            "observation_domain_id": 42, "template_id": 256, "variant": "A",
        },
    )
    await client.post(
        "/samples/template",
        json={
            "src_ip": "127.0.0.1", "src_port": 5555,
            "observation_domain_id": 42, "template_id": 257, "variant": "B",
        },
    )
    q256 = await manager.query("127.0.0.1", 5555, 42, 256)
    q257 = await manager.query("127.0.0.1", 5555, 42, 257)
    assert q256["egress_bytes"] == {9: 100}
    assert q257["egress_bytes"] == {9: 100}

    # 原样重发整份多集合报文 -> 出口字节只计一次
    resp = await client.post("/samples/resend", json={"index": 0})
    assert resp.status_code == 200
    q256 = await manager.query("127.0.0.1", 5555, 42, 256)
    q257 = await manager.query("127.0.0.1", 5555, 42, 257)
    assert q256["egress_bytes"] == {9: 100}
    assert q257["egress_bytes"] == {9: 100}
    assert q256["duplicate_datagrams"] == 1
