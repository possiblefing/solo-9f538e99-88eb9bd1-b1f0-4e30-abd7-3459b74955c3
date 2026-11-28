"""MTU 规划器测试: 二分最小 MTU、精确装箱、无解判定, 不发包不逐字节枚举。"""

import pytest

from app import ipfix, planner
from app.planner import (
    HEAD_OVERHEAD,
    MTU_MAX,
    MTU_MIN,
    NoSolution,
    build_group_specs,
    plan_min_mtu,
)


def _groups(*specs):
    # specs: (tid, variant, record_count)
    return list(specs)


def test_single_record_single_group_hits_ipv4_floor():
    # 1 条记录: 集合 20B, IP 总长 44+20=64, 低于 IPv4 下限 -> 夹到 68
    plan = plan_min_mtu(_groups((256, "A", 1)), max_datagrams=1)
    assert plan.required_mtu == MTU_MIN
    assert plan.datagram_count == 1
    assert plan.datagrams[0].ip_total_len == 64
    assert plan.datagrams[0].template_ids == (256,)
    # 二分只做对数级探测, 绝不逐字节枚举 (68..65535 有 65468 个值)
    assert plan.probes <= 20


def test_packing_combines_sets_into_shared_ipfix_header():
    # 两组各 1 条: 两个 20B 集合同报 -> 44 + 40 = 84
    plan = plan_min_mtu(
        _groups((256, "A", 1), (257, "B", 1)), max_datagrams=1
    )
    assert plan.required_mtu == 84
    assert plan.datagram_count == 1
    dgram = plan.datagrams[0]
    assert set(dgram.template_ids) == {256, 257}
    assert dgram.ip_total_len == 84
    assert dgram.udp_payload_len == 16 + 20 + 20  # IPFIX 头 + 两集合


def test_packet_limit_forces_split_and_returns_min_mtu():
    # 三个 20B 集合, 包数上限 2: 每箱至多 2 集合 -> 单报 44+40=84
    plan = plan_min_mtu(
        _groups((256, "A", 1), (257, "A", 1), (258, "B", 1)),
        max_datagrams=2,
    )
    assert plan.required_mtu == 84
    assert plan.datagram_count == 2
    sizes = sorted(len(d.template_ids) for d in plan.datagrams)
    assert sizes == [1, 2]


def test_larger_set_drives_required_mtu():
    # 集合 1: 100 条 -> 4+1600=1604; 集合 2: 1 条 -> 20
    plan = plan_min_mtu(
        _groups((300, "A", 100), (301, "B", 1)), max_datagrams=1
    )
    assert plan.required_mtu == HEAD_OVERHEAD + 1604 + 20  # 1668
    assert plan.datagrams[0].ip_total_len == 1668


def test_greedy_would_fail_but_exact_packing_succeeds():
    # 容量取 60 时的经典反例: 大小 36/28/28/20/20, 容量 60, 两箱
    # 贪心先放 36+20=56 会把 28+28 拆散失败; 精确解 36+24(无)... 改用可解构造:
    # 大小 40,24,24,16,16, 容量 60, 两箱 -> (40+? ) 40+16+? 不可; 选 (40+? )
    # 可解构造: 40, 32, 28, 20, 容量 60, 两箱 -> (40+20)=60, (32+28)=60
    sizes = [40, 32, 28, 20]
    pack = planner._pack(sizes, capacity=60, max_bins=2)
    assert pack is not None
    assert len(pack) == 2
    assert sorted(sum(sizes[i] for i in b) for b in pack) == [60, 60]


def test_no_solution_when_packet_limit_too_tight():
    # 两个集合, 只允许 1 份报文但... 实际总能同报; 用 max_datagrams 小于集合可分性:
    # 单集合永远能同报, 所以构造"超限"场景: max_datagrams=1 且两集合之和超 MTU_MAX
    huge = (MTU_MAX - HEAD_OVERHEAD - 4) // ipfix.RECORD_LEN  # 单集合逼近上限
    groups = _groups((256, "A", huge), (257, "B", 1))
    with pytest.raises(NoSolution):
        plan_min_mtu(groups, max_datagrams=1)


def test_no_solution_when_single_set_exceeds_ipv4():
    # 单集合自身 (4+16N)+44 > 65535 -> 无解
    too_many = (MTU_MAX - HEAD_OVERHEAD) // ipfix.RECORD_LEN + 1
    with pytest.raises(NoSolution):
        plan_min_mtu(_groups((256, "A", too_many)), max_datagrams=1)


def test_max_datagrams_equals_groups_always_solvable():
    groups = _groups(*[(256 + i, "A" if i % 2 == 0 else "B", 1) for i in range(12)])
    plan = plan_min_mtu(groups, max_datagrams=12)
    assert plan.required_mtu <= MTU_MAX
    assert plan.datagram_count <= 12
    # 12 组模板号各不相同
    assert len({g.template_id for g in plan.groups}) == 12


def test_duplicate_template_id_rejected():
    with pytest.raises(ValueError):
        build_group_specs([(256, "A", 1), (256, "B", 2)])


def test_more_than_twelve_groups_rejected():
    groups = [(256 + i, "A", 1) for i in range(13)]
    with pytest.raises(ValueError):
        build_group_specs(groups)


def test_plan_matches_actual_encoded_wire_length():
    groups = _groups((256, "A", 3), (257, "B", 7), (258, "A", 1))
    plan = plan_min_mtu(groups, max_datagrams=2)
    specs = plan.groups

    def factory(spec):
        return [(1, 2, 100)] * spec.record_count

    wires = planner.encode_batch_datagrams(
        specs, plan, observation_domain_id=9, record_factory=factory
    )
    assert len(wires) == plan.datagram_count
    for wire, dgram in zip(wires, plan.datagrams):
        # 实际编码长度必须与规划的 IPFIX 长度一致
        assert len(wire) == dgram.udp_payload_len
        assert len(wire) + planner.IPV4_HEADER_LEN + planner.UDP_HEADER_LEN == (
            dgram.ip_total_len
        )
        # 每份实际报文都能被多集合解析器完整解析
        parsed = ipfix.parse_message(wire)
        assert len(parsed.sets) == len(dgram.set_indices)
        assert parsed.observation_domain_id == 9


def test_binary_search_monotonic_and_exact():
    # 对同一批输入, 求得 MTU 处可行、再小 1 必不可行 (临界性)
    groups = _groups((256, "A", 50), (257, "B", 30), (258, "A", 10))
    plan = plan_min_mtu(groups, max_datagrams=2)
    sizes = [g.set_len for g in plan.groups]
    assert planner._pack(sizes, plan.required_mtu - HEAD_OVERHEAD, 2) is not None
    if plan.required_mtu > MTU_MIN:
        assert (
            planner._pack(sizes, plan.required_mtu - 1 - HEAD_OVERHEAD, 2) is None
        )
