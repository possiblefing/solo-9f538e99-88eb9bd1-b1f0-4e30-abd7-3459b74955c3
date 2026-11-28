"""真实 loopback UDP: 多集合报文经 socket 实发, 覆盖临界 MTU 装法与混合收包。"""

import asyncio
import socket

import pytest

from app import ipfix, planner
from app.main import create_app
from app.manager import IpfixManager
from app.sender import SampleSender
from app.storage import BodyStore


def _free_udp_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


async def _wait(coro_factory, predicate, tries=50, delay=0.02):
    last = None
    for _ in range(tries):
        last = await coro_factory()
        if last is not None and predicate(last):
            return last
        await asyncio.sleep(delay)
    return last


@pytest.mark.asyncio
async def test_real_udp_multiset_batch_at_critical_mtu(tmp_path, monkeypatch):
    port = _free_udp_port()
    monkeypatch.setenv("IPFIX_UDP_HOST", "127.0.0.1")
    monkeypatch.setenv("IPFIX_UDP_PORT", str(port))
    monkeypatch.setenv("IPFIX_SPILL_DIR", str(tmp_path / "spill"))

    store = BodyStore(tmp_path / "spill")
    manager = IpfixManager(store, limit_bytes=128 * 1024)
    sender = SampleSender("127.0.0.1", port)
    app = create_app(manager=manager, sender=sender, start_udp=True)

    src_port = 5566
    odid = 77
    groups = [
        (256, "A", 3),
        (257, "B", 5),
        (258, "A", 2),
    ]
    plan = planner.plan_min_mtu(groups, max_datagrams=2)

    def factory(spec):
        return [ipfix.DataRecord(1, 9, 100)] * spec.record_count

    wires = planner.encode_batch_datagrams(
        plan.groups, plan, odid, record_factory=factory, export_time=123
    )
    meta = [
        {
            "ip_total_len": d.ip_total_len,
            "ipfix_len": d.udp_payload_len,
            "template_ids": list(d.template_ids),
        }
        for d in plan.datagrams
    ]

    async with app.router.lifespan_context(app):
        items = sender.send_batch(
            datagrams=wires,
            src_ip="127.0.0.1",
            src_port=src_port,
            observation_domain_id=odid,
            datagram_meta=meta,
        )
        # 真实 socket 发出的报文长度与规划完全一致
        for item, dgram in zip(items, plan.datagrams):
            assert item["bytes"] == dgram.udp_payload_len
            assert item["ip_total_len"] == dgram.ip_total_len

        # 三个分组都进入待确认 (模板未到), 各 1 份暂存集合
        for tid, _variant, count in groups:
            q = await _wait(
                lambda tid=tid: manager.query("127.0.0.1", src_port, odid, tid),
                lambda g: g is not None and g["pending_datagrams"] == 1,
            )
            assert q is not None
            assert q["pending_bytes"] == 4 + 16 * count

        # 三个模板到达 -> 全部补计
        for tid, variant, _c in groups:
            sender.send_template(
                variant=variant,
                src_ip="127.0.0.1",
                src_port=src_port,
                observation_domain_id=odid,
                template_id=tid,
            )
        for tid, _v, count in groups:
            q = await _wait(
                lambda tid=tid: manager.query("127.0.0.1", src_port, odid, tid),
                lambda g: g is not None and g["status"] == "active",
            )
            assert q["egress_bytes"] == {9: 100 * count}

        # 原样重发第一份多集合报文 -> 整报判重, 字节不重复累计
        before = sender.sent[0]["payload_hex"]
        sender.resend(0)
        await asyncio.sleep(0.3)
        for tid, _v, count in groups:
            q = await manager.query("127.0.0.1", src_port, odid, tid)
            assert q["egress_bytes"] == {9: 100 * count}
        tids_in_first = plan.datagrams[0].template_ids
        for tid in tids_in_first:
            q = await manager.query("127.0.0.1", src_port, odid, tid)
            assert q["duplicate_datagrams"] == 1
        assert sender.sent[-1]["payload_hex"] == before

    sender.close()


@pytest.mark.asyncio
async def test_real_udp_malformed_multiset_is_whole_dropped(tmp_path, monkeypatch):
    port = _free_udp_port()
    monkeypatch.setenv("IPFIX_UDP_HOST", "127.0.0.1")
    monkeypatch.setenv("IPFIX_UDP_PORT", str(port))
    monkeypatch.setenv("IPFIX_SPILL_DIR", str(tmp_path / "spill"))

    store = BodyStore(tmp_path / "spill")
    manager = IpfixManager(store, limit_bytes=128 * 1024)
    sender = SampleSender("127.0.0.1", port)
    app = create_app(manager=manager, sender=sender, start_udp=True)

    async with app.router.lifespan_context(app):
        good = ipfix.encode_data_set([(1, 2, 100)], "A", 256)
        bad = (257).to_bytes(2, "big") + (7).to_bytes(2, "big") + b"\x00" * 3
        raw = ipfix.encode_message([good, bad], observation_domain_id=5)
        sock = sender._socket_for("127.0.0.1", 5577)
        sock.sendto(raw, ("127.0.0.1", port))
        await asyncio.sleep(0.3)
        assert manager.malformed_datagrams == 1
        assert manager.snapshot()["group_count"] == 0

    sender.close()
