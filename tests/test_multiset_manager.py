"""一报多集合管理器语义: 整报入账、集合级暂存、同报模板先注册、整报去重。"""

import pytest

from app import ipfix
from app.manager import ACTIVE_STATUS, PENDING_STATUS, IpfixManager

SRC = ("127.0.0.1", 5000)
ODID = 1


async def _send(manager: IpfixManager, raw: bytes, src=SRC):
    return await manager.handle_datagram(raw, src[0], src[1])


def _multi(sets, odid=ODID, seq=0):
    return ipfix.encode_message(sets, odid, sequence=seq)


async def test_mixed_datagram_known_set_counted_unknown_set_staged(manager):
    # 组 256 模板已到; 同报再带一个缺模板的 257 数据集合
    await _send(manager, ipfix.encode_template("A", ODID, template_id=256))
    raw = _multi(
        [
            ipfix.encode_data_set([(1, 7, 100), (2, 7, 50)], "A", 256),
            ipfix.encode_data_set([(3, 8, 900)], "B", 257),
        ]
    )
    result = await _send(manager, raw)
    assert result["accepted"] is True and result["set_count"] == 2

    # 已有模板的集合照常计入出口字节
    q256 = await manager.query(*SRC, ODID, 256)
    assert q256["status"] == ACTIVE_STATUS
    assert q256["egress_bytes"] == {7: 150}

    # 缺模板的集合单独暂存, 受原限额约束
    q257 = await manager.query(*SRC, ODID, 257)
    assert q257["status"] == PENDING_STATUS
    assert q257["pending_datagrams"] == 1
    # 暂存按集合口径 = 4 集合头 + 16 记录 = 20 字节
    assert q257["pending_bytes"] == 20
    assert manager.budget.current_bytes == 20

    # 模板 257 到达 -> 补计, 预算归零
    await _send(manager, ipfix.encode_template("B", ODID, template_id=257))
    q257 = await manager.query(*SRC, ODID, 257)
    assert q257["status"] == ACTIVE_STATUS
    assert q257["egress_bytes"] == {8: 900}
    assert manager.budget.current_bytes == 0


async def test_template_and_data_same_datagram_backfills_immediately(manager):
    # 同报模板先注册: 数据集合无需进入 pending
    raw = _multi(
        [
            ipfix.encode_template_set("A", 256),
            ipfix.encode_data_set([(1, 5, 333)], "A", 256),
        ]
    )
    await _send(manager, raw)
    q = await manager.query(*SRC, ODID, 256)
    assert q["status"] == ACTIVE_STATUS
    assert q["egress_bytes"] == {5: 333}
    assert q["pending_datagrams"] == 0
    assert manager.budget.current_bytes == 0


async def test_malformed_set_entire_datagram_not_booked(manager):
    good = ipfix.encode_data_set([(1, 2, 100)], "A", 256)
    # 畸形集合: 长度 5 不是 16 的整数倍
    bad = (257).to_bytes(2, "big") + (5).to_bytes(2, "big") + b"\x00"
    raw = _multi([good, bad])
    result = await _send(manager, raw)
    assert result["accepted"] is False and result["reason"] == "malformed"
    assert manager.malformed_datagrams == 1
    # 整报不入账: 没有任何分组被创建
    assert manager.snapshot()["group_count"] == 0
    assert manager.budget.current_bytes == 0


async def test_template_conflict_in_datagram_rejects_whole(manager):
    await _send(manager, ipfix.encode_template("A", ODID, template_id=256))
    raw = _multi(
        [
            ipfix.encode_data_set([(1, 2, 100)], "A", 256),
            ipfix.encode_template_set("B", 256),  # 同模板号变体冲突
        ]
    )
    result = await _send(manager, raw)
    assert result["accepted"] is False
    assert manager.malformed_datagrams == 1
    # 同报中本应计入的数据集合也因整报拒绝而不入账
    q = await manager.query(*SRC, ODID, 256)
    assert q["egress_bytes"] == {}


async def test_resend_multiset_datagram_counts_egress_once(manager):
    await _send(manager, ipfix.encode_template("A", ODID, template_id=256))
    await _send(manager, ipfix.encode_template("B", ODID, template_id=257))
    raw = _multi(
        [
            ipfix.encode_data_set([(1, 7, 100)], "A", 256),
            ipfix.encode_data_set([(1, 8, 200)], "B", 257),
        ]
    )
    await _send(manager, raw)
    # 原样重发同一报文 (字节完全一致)
    await _send(manager, raw)

    q256 = await manager.query(*SRC, ODID, 256)
    q257 = await manager.query(*SRC, ODID, 257)
    # 出口字节只计一次
    assert q256["egress_bytes"] == {7: 100}
    assert q257["egress_bytes"] == {8: 200}
    assert q256["duplicate_datagrams"] == 1
    assert q257["duplicate_datagrams"] == 1
    assert q256["data_datagrams"] == 1


async def test_dedup_is_scoped_per_source(manager):
    # 不同源端口的相同净荷不算重复
    raw = ipfix.encode_data([(1, 2, 100)], "A", ODID, template_id=256)
    await _send(manager, raw, src=("127.0.0.1", 5001))
    await _send(manager, raw, src=("127.0.0.1", 5002))
    q1 = await manager.query("127.0.0.1", 5001, ODID, 256)
    q2 = await manager.query("127.0.0.1", 5002, ODID, 256)
    assert q1["pending_datagrams"] == 1 and q2["pending_datagrams"] == 1
    assert q1["duplicate_datagrams"] == 0


async def test_over_limit_drops_only_staged_set_other_set_still_counts(manager):
    await manager.set_limit(16)  # 暂存集合需 20 字节 -> 超限
    await _send(manager, ipfix.encode_template("A", ODID, template_id=256))
    raw = _multi(
        [
            ipfix.encode_data_set([(1, 7, 100)], "A", 256),  # 模板已知, 直接计入
            ipfix.encode_data_set([(1, 9, 200)], "B", 257),  # 缺模板, 暂存超限
        ]
    )
    result = await _send(manager, raw)
    staged = next(s for s in result["sets"] if s["template_id"] == 257)
    assert staged["accepted"] is False and staged["reason"] == "over_limit_dropped"

    q256 = await manager.query(*SRC, ODID, 256)
    q257 = await manager.query(*SRC, ODID, 257)
    assert q256["egress_bytes"] == {7: 100}          # 同报已有模板的仍计入
    assert q257["over_limit_drops"] == 1
    assert q257["incomplete"] is True
    assert q257["pending_datagrams"] == 0


async def test_three_sets_two_groups_one_datagram_all_applied(manager):
    raw = _multi(
        [
            ipfix.encode_template_set("A", 256),
            ipfix.encode_data_set([(1, 7, 10)], "A", 256),
            ipfix.encode_data_set([(1, 7, 20)], "A", 256),
        ]
    )
    await _send(manager, raw)
    q = await manager.query(*SRC, ODID, 256)
    assert q["status"] == ACTIVE_STATUS
    assert q["egress_bytes"] == {7: 30}
    assert q["data_datagrams"] == 2


async def test_concurrent_identical_multiset_datagram_booked_once(manager):
    # 模板+数据同报, 并发投递 8 份相同报文: 只入账一次, 每组只记 7 次重复
    tset = ipfix.encode_template_set("A", 256)
    dset = ipfix.encode_data_set([(1, 2, 50)], "A", 256)
    msg = _multi([tset, dset])
    import asyncio

    results = await asyncio.gather(
        *[_send(manager, msg) for _ in range(8)]
    )
    assert sum(1 for r in results if r.get("duplicate")) == 7
    q = await manager.query(*SRC, ODID, 256)
    assert q["egress_bytes"] == {2: 50}
    assert q["data_datagrams"] == 1
    assert q["duplicate_datagrams"] == 7


async def test_same_template_conflict_leaves_no_group(manager):
    raw = _multi(
        [
            ipfix.encode_template_set("A", 256),
            ipfix.encode_template_set("B", 256),
        ]
    )
    result = await _send(manager, raw)
    assert result["accepted"] is False
    assert manager.snapshot()["group_count"] == 0
    assert manager.malformed_datagrams == 1
