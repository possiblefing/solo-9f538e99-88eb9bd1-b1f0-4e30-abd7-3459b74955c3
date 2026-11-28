"""IPv4 路径 MTU 规划: 在包数上限内求能发完整批集合的最小 MTU。

问题模型
========
每组记录编码为一个**不可拆分的数据集合** (整组作为一个集合), 一份 IPFIX
报文可装任意多个集合。报文字节构成::

    IP 总长度 = 20 (无选项 IPv4 头) + 8 (UDP 头) + 16 (IPFIX 头) + Σ 集合长度

即单份报文的 IP 总长度 = 44 + Σ set_len, 所需路径 MTU = max(各报文 IP 总长度)。

算法 (不枚举 MTU 的每个字节值, 也不试发包)
==========================================
1. 集合能否装入给定 MTU 的判定是一个经典一维装箱 (bin packing): 每个箱子
   容量为 ``MTU - 44``, 集合不可拆分, 用带剪枝的精确 DFS 判定所需箱数
   是否 ≤ 包数上限 (集合至多 12 组, 精确解可在毫秒级完成)。
2. 可行性关于 MTU 单调, 因此在 ``[68, 65535]`` 上做**二分搜索**, 仅约 16
   次装箱探测即可定位最小可行 MTU —— 不枚举 68..65535 的每个字节值。
3. 先做两条无解前置判定:
   a. 单个集合本身就超过 65535 (连一个报都装不下);
   b. 即使 MTU=65535, 所需包数仍超过包数上限。
"""

from __future__ import annotations

from dataclasses import dataclass

from . import ipfix

# 无选项 IPv4 头 20 + UDP 头 8 + IPFIX 消息头 16
IPV4_HEADER_LEN = 20
UDP_HEADER_LEN = 8
IPFIX_HEADER_LEN = ipfix.HEADER_LEN
HEAD_OVERHEAD = IPV4_HEADER_LEN + UDP_HEADER_LEN + IPFIX_HEADER_LEN  # 44

MTU_MIN = 68          # IPv4 最小路径 MTU (RFC 791)
MTU_MAX = 0xFFFF      # IPv4 总长度 16 位字段上限
MAX_GROUPS = 12


class NoSolution(Exception):
    """给定包数上限内不存在可行 MTU。"""


@dataclass(frozen=True)
class GroupSpec:
    """一组记录的规划输入: 整组编码为一个数据集合。"""

    template_id: int
    variant: str
    record_count: int
    # 该集合在线长度 (含 4 字节集合头); 记录定长 16B
    set_len: int


@dataclass(frozen=True)
class DatagramPlan:
    """装箱结果中的一份报文。"""

    index: int
    set_indices: tuple[int, ...]
    udp_payload_len: int      # IPFIX 报文长度 = 16 + Σ set_len
    ip_total_len: int         # IP 总长度 = 44 + Σ set_len
    template_ids: tuple[int, ...]


@dataclass(frozen=True)
class MtuPlan:
    required_mtu: int
    datagram_count: int
    max_datagrams: int
    datagrams: tuple[DatagramPlan, ...]
    probes: int               # 二分过程中的装箱探测次数 (非逐字节枚举)
    groups: tuple[GroupSpec, ...]

    @property
    def fits_ipv4(self) -> bool:
        return self.required_mtu <= MTU_MAX


def build_group_specs(
    groups: list[tuple[int, str, int]],
) -> tuple[GroupSpec, ...]:
    """把 (模板号, 变体, 记录数) 列表换算为集合长度描述。

    数据集合长度 = 4 (集合头) + 16 × 记录数。
    """

    if not groups:
        raise ValueError("至少需要一组记录")
    if len(groups) > MAX_GROUPS:
        raise ValueError(f"同一源和观察域至多 {MAX_GROUPS} 组记录")
    specs: list[GroupSpec] = []
    seen_ids: set[int] = set()
    for template_id, variant, record_count in groups:
        if not 256 <= template_id <= 0xFFFF:
            raise ValueError(f"模板号 {template_id} 不在 [256, 65535]")
        if template_id in seen_ids:
            raise ValueError(f"模板号 {template_id} 在本批中重复, 各组必须指定不同模板号")
        seen_ids.add(template_id)
        if variant not in ipfix.TEMPLATE_FIELDS:
            raise ValueError(f"未知模板变体 {variant!r}, 仅支持 A/B")
        if record_count < 1:
            raise ValueError("每组至少一条记录")
        set_len = ipfix.SET_HEADER_LEN + ipfix.RECORD_LEN * record_count
        specs.append(
            GroupSpec(
                template_id=template_id,
                variant=variant,
                record_count=record_count,
                set_len=set_len,
            )
        )
    return tuple(specs)


def _pack(sizes: list[int], capacity: int, max_bins: int) -> list[list[int]] | None:
    """精确装箱: 把 sizes 装入容量 capacity 的箱子, 箱数 ≤ max_bins 时返回分配。

    DFS + 剪枝:
      * 集合按大小降序装入, 大集合先放, 快速触底;
      * 跳过容量相同的空箱 (放入任一空箱等价);
      * 放入空箱仍失败则不再尝试更空的箱 (对称剪枝);
      * 已用箱数超过 max_bins 立即剪枝。
    """

    order = sorted(range(len(sizes)), key=lambda i: sizes[i], reverse=True)
    bins: list[list[int]] = []
    loads: list[int] = []

    def dfs(pos: int) -> bool:
        if pos >= len(order):
            return True
        if len(bins) > max_bins:
            return False
        idx = order[pos]
        size = sizes[idx]
        # 集合不可拆分: 单集合超过箱容量时任何装法都不可行
        if size > capacity:
            return False
        last_load = -1
        for b in range(len(bins)):
            if loads[b] == last_load:
                continue  # 同等余量的箱子等价
            if loads[b] + size <= capacity:
                bins[b].append(idx)
                loads[b] += size
                if dfs(pos + 1):
                    return True
                loads[b] -= size
                bins[b].pop()
                last_load = loads[b]
                if loads[b] == 0:
                    break  # 放入空箱都失败, 其余空箱不必再试
        # 开一个新箱
        if len(bins) < max_bins:
            bins.append([idx])
            loads.append(size)
            if dfs(pos + 1):
                return True
            loads.pop()
            bins.pop()
        return False

    if dfs(0):
        return bins
    return None


def plan_min_mtu(
    groups: list[tuple[int, str, int]] | tuple[GroupSpec, ...],
    max_datagrams: int,
) -> MtuPlan:
    """求完整批可在 max_datagrams 份报文内发出的最小 IPv4 路径 MTU。

    参数
    ----
    groups:
        ``(模板号, 变体, 记录数)`` 列表 (至多 12 组), 或已构造的 GroupSpec。
    max_datagrams:
        包数上限 (≥1)。

    异常
    ----
    NoSolution: 单集合超 IPv4 上限, 或 65535 MTU 下仍需超过包数上限。
    """

    if max_datagrams < 1:
        raise ValueError("包数上限至少为 1")
    if isinstance(groups, tuple) and groups and isinstance(groups[0], GroupSpec):
        specs = groups  # type: ignore[assignment]
    else:
        specs = build_group_specs(list(groups))  # type: ignore[arg-type]

    sizes = [g.set_len for g in specs]

    # 无解前置判定 a: 最大集合连单独一份报文都超过 IPv4 上限
    largest = max(sizes)
    if HEAD_OVERHEAD + largest > MTU_MAX:
        raise NoSolution(
            f"最大数据集合 {largest} 字节, 单报 IP 总长度 "
            f"{HEAD_OVERHEAD + largest} 超过 IPv4 上限 {MTU_MAX}, 无解"
        )

    full_capacity = MTU_MAX - HEAD_OVERHEAD
    # 无解前置判定 b: MTU 拉满时包数仍超上限
    full_pack = _pack(sizes, full_capacity, max_datagrams)
    if full_pack is None:
        needed = len(_pack(sizes, full_capacity, len(sizes)) or [])
        raise NoSolution(
            f"MTU={MTU_MAX} 时整批仍需 {needed} 份报文, 超过包数上限 "
            f"{max_datagrams}, 在 IPv4 上限内无解"
        )

    # 二分最小可行 MTU: 容量随 MTU 线性, 可行性单调
    probes = 0
    lo, hi = MTU_MIN, MTU_MAX

    def feasible(mtu: int) -> bool:
        nonlocal probes
        probes += 1
        # 容量不得为负: MTU 低于 44 时 (IPv4 下限 68 的边界场景) 按 0 容量处理,
        # 任何非空集合都装不下
        capacity = max(0, mtu - HEAD_OVERHEAD)
        return _pack(sizes, capacity, max_datagrams) is not None

    while lo < hi:
        mid = (lo + hi) // 2
        if feasible(mid):
            hi = mid
        else:
            lo = mid + 1
    required_mtu = lo

    # 用求得的最小 MTU 复算一次, 拿到确定的装箱方案作为装法
    final_pack = _pack(sizes, required_mtu - HEAD_OVERHEAD, max_datagrams)
    assert final_pack is not None
    datagrams: list[DatagramPlan] = []
    for i, members in enumerate(final_pack):
        member_tuple = tuple(sorted(members))
        set_sum = sum(sizes[j] for j in member_tuple)
        datagrams.append(
            DatagramPlan(
                index=i,
                set_indices=member_tuple,
                udp_payload_len=IPFIX_HEADER_LEN + set_sum,
                ip_total_len=HEAD_OVERHEAD + set_sum,
                template_ids=tuple(specs[j].template_id for j in member_tuple),
            )
        )
    return MtuPlan(
        required_mtu=required_mtu,
        datagram_count=len(datagrams),
        max_datagrams=max_datagrams,
        datagrams=tuple(datagrams),
        probes=probes,
        groups=tuple(specs),
    )


def encode_batch_datagrams(
    specs: tuple[GroupSpec, ...],
    plan: MtuPlan,
    observation_domain_id: int,
    *,
    record_factory,
    export_time: int = 0,
    base_sequence: int = 0,
) -> list[bytes]:
    """按 MtuPlan 的装法把各组数据集合封装成完整 IPFIX 报文。

    record_factory(group_spec) -> [(ingress, egress, octets), ...] 由调用方
    提供, 保证规划用的集合长度与实际编码完全一致 (同记录数、定长 16B)。
    """

    datagrams: list[bytes] = []
    for dgram in plan.datagrams:
        set_bytes: list[bytes] = []
        for j in dgram.set_indices:
            spec = specs[j]
            records = record_factory(spec)
            if len(records) != spec.record_count:
                raise ValueError(
                    f"组 tid={spec.template_id} 实际记录数 {len(records)} "
                    f"与规划记录数 {spec.record_count} 不一致"
                )
            set_bytes.append(
                ipfix.encode_data_set(records, spec.variant, spec.template_id)
            )
        datagrams.append(
            ipfix.encode_message(
                set_bytes,
                observation_domain_id,
                export_time=export_time,
                sequence=base_sequence + dgram.index,
            )
        )
    return datagrams
