"""分组状态机 + 全局字节预算 + 模板迟到补计 (支持一报多集合)。

关键语义:
  * 分组键 = (源 IP, 源端口, 观察域 ID, 模板号); 同组模板固定。
  * 整报解析: 一份报文先完整解析所有集合, 任一集合畸形则整报不入账
    (malformed_datagrams 计数后丢弃, 不产生任何模板/数据/暂存副作用)。
  * 整报去重: 按整份 UDP 净荷 SHA-256, 在同一 (源 IP, 源端口) 范围内去重;
    重复报文不累加任何集合, 仅给其涉及的分组记 duplicate_datagrams。
  * 同报模板先注册: 同一份报文里模板集合先生效, 随后的数据集合若模板已知
    则直接计入; 模板仍缺的数据集合单独进入待确认。
  * 缺模板: 数据**集合**进入待确认存储, 按集合在线长度 (集合头+正文) 受
    全局字节预算约束; 同报内已有模板的集合照常计入 /groups/query 出口字节。
  * 模板到达: 组锁内串行补计, 按出接口累加 octetDeltaCount; 补计期间
    同组查询只能看到补计前或补计后的完整快照, 其他组的收发不受影响。
  * 原样重发: 按整份 UDP 净荷哈希去重, 不重复累加 (出口字节只计一次)。
  * 全局预算: 待确认集合正文 (内存/临时盘) 与补计暂算结果统一计入字节上限,
    超限只丢当份集合并标记本组统计不完整。
"""

from __future__ import annotations
import asyncio
import hashlib
import struct
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from . import ipfix
from .storage import BodyStore, StoredBody

PENDING_STATUS = "pending_confirmation"
ACTIVE_STATUS = "active"

PENDING_TEXT = "待确认：模板未到，流量尚未计入（不等于出口无流量）"
ACTIVE_TEXT = "活跃：模板已到，按出接口计入字节数"

# 补计暂算结果的记账口径 (见 _backfill 注释)
INTERMEDIATE_BYTES_PER_RECORD = 16   # 解析出的工作记录
INTERMEDIATE_BYTES_PER_EGRESS = 32   # 每个新出口的暂存计数槽


class OverLimit(Exception):
    """全局待确认字节预算不足。"""


@dataclass
class Budget:
    limit_bytes: int
    current_bytes: int = 0
    peak_bytes: int = 0
    memory_bytes: int = 0
    disk_bytes: int = 0
    peak_intermediate_bytes: int = 0
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def try_allocate(self, amount: int) -> bool:
        async with self._lock:
            if self.current_bytes + amount > self.limit_bytes:
                return False
            self.current_bytes += amount
            # 分配时先按内存记账; 若正文落到临时盘, 再由 reclassify 转到盘口径
            self.memory_bytes += amount
            self.peak_bytes = max(self.peak_bytes, self.current_bytes)
            return True

    async def reclassify(self, amount: int, on_disk: bool) -> None:
        async with self._lock:
            if on_disk:
                self.memory_bytes -= amount
                self.disk_bytes += amount
            # 内存驻留时无需调整 (try_allocate 已计入 memory_bytes)

    @asynccontextmanager
    async def intermediate_scope(self, amount: int):
        """补计暂算结果占用: 进入即校验, 不足抛 OverLimit, 退出释放。

        注意: 补计外层会持有 budget 自身的锁, 因此这里走同步快路径。
        """

        if amount <= 0:
            yield
            return
        if self.current_bytes + amount > self.limit_bytes:
            raise OverLimit()
        self.current_bytes += amount
        self.peak_bytes = max(self.peak_bytes, self.current_bytes)
        self.peak_intermediate_bytes = max(self.peak_intermediate_bytes, amount)
        try:
            yield
        finally:
            self.current_bytes -= amount

    def snapshot(self) -> dict:
        return {
            "limit_bytes": self.limit_bytes,
            "current_bytes": self.current_bytes,
            "peak_bytes": self.peak_bytes,
            "memory_bytes": self.memory_bytes,
            "disk_bytes": self.disk_bytes,
            "peak_intermediate_bytes": self.peak_intermediate_bytes,
        }

    @asynccontextmanager
    async def locked(self):
        """对外暴露的预算锁临界区 (补计/重置需要在同一临界区内完成多步操作)。"""

        async with self._lock:
            yield

    def reset_counters(self) -> None:
        self.current_bytes = 0
        self.peak_bytes = 0
        self.memory_bytes = 0
        self.disk_bytes = 0
        self.peak_intermediate_bytes = 0


@dataclass
class PendingEntry:
    stored: StoredBody
    payload_hash: str
    order: int


@dataclass
class GroupState:
    key: str
    src_ip: str
    src_port: int
    observation_domain_id: int
    template_id: int
    status: str = PENDING_STATUS
    template_variant: str | None = None
    template: ipfix.Template | None = None
    pending: list[PendingEntry] = field(default_factory=list)
    egress_bytes: dict[int, int] = field(default_factory=dict)
    over_limit_drops: int = 0
    incomplete: bool = False
    backfill_read_bytes: int = 0
    total_datagrams: int = 0
    template_datagrams: int = 0
    data_datagrams: int = 0
    duplicate_datagrams: int = 0
    pending_bytes: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def summary(self) -> dict:
        return {
            "group_key": self.key,
            "src_ip": self.src_ip,
            "src_port": self.src_port,
            "observation_domain_id": self.observation_domain_id,
            "template_id": self.template_id,
            "status": self.status,
            "status_text": PENDING_TEXT if self.status == PENDING_STATUS else ACTIVE_TEXT,
            "template_variant": self.template_variant,
            "egress_bytes": dict(sorted(self.egress_bytes.items())),
            "pending_datagrams": len(self.pending),
            "pending_bytes": self.pending_bytes,
            "over_limit_drops": self.over_limit_drops,
            "incomplete": self.incomplete,
            "backfill_read_bytes": self.backfill_read_bytes,
            "total_datagrams": self.total_datagrams,
            "template_datagrams": self.template_datagrams,
            "data_datagrams": self.data_datagrams,
            "duplicate_datagrams": self.duplicate_datagrams,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class IpfixManager:
    def __init__(self, store: BodyStore, limit_bytes: int = 128 * 1024):
        self.store = store
        self.budget = Budget(limit_bytes=limit_bytes)
        self.groups: dict[str, GroupState] = {}
        self._group_locks: dict[str, asyncio.Lock] = {}
        self._order = 0
        self.malformed_datagrams = 0
        # 整报去重: (源 IP, 源端口) -> 已入账报文净荷哈希集合
        self._seen_datagrams: dict[tuple[str, int], set[str]] = {}
        self._seen_lock = asyncio.Lock()

    @staticmethod
    def group_key(
        src_ip: str, src_port: int, observation_domain_id: int, template_id: int
    ) -> str:
        return f"{src_ip}:{src_port}/odid{observation_domain_id}/tid{template_id}"

    def _lock_for(self, key: str) -> asyncio.Lock:
        lock = self._group_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._group_locks[key] = lock
        return lock

    def _get_or_create(
        self, src_ip: str, src_port: int, domain_id: int, template_id: int
    ) -> GroupState:
        key = self.group_key(src_ip, src_port, domain_id, template_id)
        group = self.groups.get(key)
        if group is None:
            group = GroupState(
                key=key,
                src_ip=src_ip,
                src_port=src_port,
                observation_domain_id=domain_id,
                template_id=template_id,
            )
            self.groups[key] = group
        return group

    # ------------------------------------------------------------------ #
    # 接收入口
    # ------------------------------------------------------------------ #

    async def handle_datagram(self, data: bytes, src_ip: str, src_port: int) -> dict:
        # 1) 整报解析: 任一集合畸形 -> 整报不入账
        try:
            msg = ipfix.parse_message(data)
        except ipfix.IpfixError:
            self.malformed_datagrams += 1
            return {"accepted": False, "reason": "malformed"}

        payload_hash = hashlib.sha256(data).hexdigest()
        source = (src_ip, src_port)

        # 2) 语义预检 (无副作用, 不创建分组): 模板变体冲突/同报同模板号冲突
        try:
            self._pre_validate(msg, src_ip, src_port)
        except ipfix.IpfixError:
            self.malformed_datagrams += 1
            return {"accepted": False, "reason": "malformed"}

        # 3) 整报级去重 (同源同净荷): 不解析入账, 仅给涉及分组记重复
        async with self._seen_lock:
            seen = self._seen_datagrams.setdefault(source, set())
            is_duplicate = payload_hash in seen

        # 预解析涉及的全部分组 (预检通过后才允许创建)
        refs = self._resolve_refs(msg, src_ip, src_port)
        group_keys = sorted({g.key for g, _set in refs})

        if is_duplicate:
            async with self._locked_groups(group_keys):
                self._count_duplicate(refs)
            return {
                "accepted": True,
                "duplicate": True,
                "group_keys": group_keys,
            }

        # 4) 按固定顺序持有所涉及分组的组锁, 保证原子入账与无死锁
        async with self._locked_groups(group_keys):
            # 双检: 等锁期间可能有相同报文先入账
            async with self._seen_lock:
                if payload_hash in self._seen_datagrams.setdefault(source, set()):
                    self._count_duplicate(refs)
                    return {
                        "accepted": True,
                        "duplicate": True,
                        "group_keys": group_keys,
                    }

            result = await self._apply(msg, data, refs)
            async with self._seen_lock:
                self._seen_datagrams.setdefault(source, set()).add(payload_hash)
            return result

    @asynccontextmanager
    async def _locked_groups(self, keys: list[str]):
        """按固定 (已排序) 键序获取多个组锁, 避免多组事务死锁。"""

        locks = [self._lock_for(k) for k in keys]
        acquired: list[asyncio.Lock] = []
        try:
            for lock in locks:
                await lock.acquire()
                acquired.append(lock)
            yield
        finally:
            for lock in reversed(acquired):
                lock.release()

    def _resolve_refs(self, msg: ipfix.ParsedMessage, src_ip: str, src_port: int):
        """返回 [(GroupState, ParsedSet), ...], 集合顺序与报文一致。"""

        refs = []
        for parsed_set in msg.sets:
            if parsed_set.kind == "template":
                assert parsed_set.template is not None
                tid = parsed_set.template.template_id
            else:
                tid = parsed_set.set_id
            group = self._get_or_create(
                src_ip, src_port, msg.observation_domain_id, tid
            )
            refs.append((group, parsed_set))
        return refs

    @staticmethod
    def _count_duplicate(refs: list[tuple[GroupState, ipfix.ParsedSet]]) -> None:
        """整报判重的计数口径:

        * ``duplicate_datagrams`` 按组去重 —— 一份报文在同一组上至多记 1 次,
          即使该报文在这一组里含多个集合;
        * ``total_datagrams`` 按集合数累计, 与正常入账路径保持一致。
        """

        now = time.time()
        seen_keys: set[str] = set()
        for group, _set in refs:
            group.total_datagrams += 1
            group.updated_at = now
            if group.key not in seen_keys:
                group.duplicate_datagrams += 1
                seen_keys.add(group.key)

    def _pre_validate(self, msg: ipfix.ParsedMessage, src_ip: str, src_port: int) -> None:
        """无副作用语义校验: 同报内模板号唯一且变体一致, 且不与既有模板冲突。

        只读取已存在的分组状态, 绝不创建分组 (畸形报文不得留下任何痕迹)。
        """

        incoming: dict[int, str] = {}
        for parsed_set in msg.sets:
            if parsed_set.kind != "template":
                continue
            assert parsed_set.template is not None
            tid = parsed_set.template.template_id
            variant = parsed_set.template.variant
            if tid in incoming and incoming[tid] != variant:
                raise ipfix.IpfixError(f"同份报文内模板 {tid} 变体冲突")
            incoming.setdefault(tid, variant)

        for tid, variant in incoming.items():
            key = self.group_key(
                src_ip, src_port, msg.observation_domain_id, tid
            )
            group = self.groups.get(key)
            if group is not None and (
                group.template is not None and group.template_variant != variant
            ):
                raise ipfix.IpfixError(
                    f"组 {group.key} 模板变体冲突: 已有 {group.template_variant}, 新到 {variant}"
                )

    async def _apply(
        self,
        msg: ipfix.ParsedMessage,
        raw: bytes,
        refs: list[tuple[GroupState, ipfix.ParsedSet]],
    ) -> dict:
        """在已持有全部相关组锁的前提下入账。"""

        # 4a) 模板集合先生效 (同报数据集合即可见到模板)
        backfill_groups: list[GroupState] = []
        for group, parsed_set in refs:
            if parsed_set.kind != "template":
                continue
            assert parsed_set.template is not None
            first_arrival = group.template is None
            if first_arrival:
                group.template = parsed_set.template
                group.template_variant = parsed_set.template.variant
                group.status = ACTIVE_STATUS
            group.template_datagrams += 1
            group.total_datagrams += 1
            group.updated_at = time.time()
            if first_arrival and group.pending:
                backfill_groups.append(group)

        # 4b) 数据集合: 模板已知直接计入; 缺模板则按集合暂存
        applied: list[dict] = []
        for group, parsed_set in refs:
            if parsed_set.kind != "data":
                continue
            group.data_datagrams += 1
            group.total_datagrams += 1
            group.updated_at = time.time()
            if group.template is None:
                applied.append(await self._stage_set(group, raw, parsed_set))
            else:
                payload = ipfix.set_payload_bytes(raw, parsed_set)
                records = ipfix.parse_records(payload, group.template)
                for rec in records:
                    group.egress_bytes[rec.egress] = (
                        group.egress_bytes.get(rec.egress, 0) + rec.octets
                    )
                applied.append(
                    {
                        "group_key": group.key,
                        "template_id": group.template_id,
                        "status": group.status,
                        "records": len(records),
                    }
                )

        # 4c) 新到模板触发本组补计 (锁内, 暂算为同步快路径)
        for group in backfill_groups:
            await self._backfill(group)

        response = {
            "accepted": True,
            "duplicate": False,
            "set_count": len(msg.sets),
            "sets": applied,
            "group_keys": sorted({g.key for g, _ in refs}),
        }
        # 单数据集合报文: 扁平化首集合结果, 兼容早期单集合调用方
        if len(msg.sets) == 1 and msg.sets[0].kind == "data":
            response.update(applied[0])
        return response

    async def _stage_set(
        self,
        group: GroupState,
        raw: bytes,
        parsed_set: ipfix.ParsedSet,
    ) -> dict:
        """缺模板的数据集合单独暂存, 按集合在线长度占用全局预算。"""

        set_bytes = ipfix.set_bytes_of(raw, parsed_set)
        charge = len(set_bytes)
        if not await self.budget.try_allocate(charge):
            # 超限只丢当前集合, 标记本组不完整; 同报其他集合不受影响
            group.over_limit_drops += 1
            group.incomplete = True
            return {
                "accepted": False,
                "reason": "over_limit_dropped",
                "group_key": group.key,
                "template_id": group.template_id,
                "status": group.status,
            }
        stored = self.store.put(group.key, set_bytes)
        await self.budget.reclassify(charge, stored.on_disk)
        self._order += 1
        group.pending.append(
            PendingEntry(
                stored=stored,
                payload_hash=hashlib.sha256(set_bytes).hexdigest(),
                order=self._order,
            )
        )
        group.pending_bytes += stored.size
        return {
            "accepted": True,
            "pending": True,
            "stored_on_disk": stored.on_disk,
            "group_key": group.key,
            "template_id": group.template_id,
            "status": group.status,
        }

    # ------------------------------------------------------------------ #
    # 补计
    # ------------------------------------------------------------------ #

    async def _backfill(self, group: GroupState) -> None:
        """组锁内执行: 逐份读取暂存集合, 按出接口补齐字节数。

        原子性: 补计期间先在局部暂算, 全部集合处理完后一次性提交
        egress_bytes 并清空 pending, 同组查询只能看到补计前或补计后的
        完整快照。

        暂算记账口径: 每份集合解析出 N 条工作记录占 16N 字节;
        每个此前不存在的出口计数槽占 32 字节。任一暂算分配超限,
        只丢当份集合并置本组 incomplete, 其余集合继续补计。
        """

        assert group.template is not None
        staged: dict[int, int] = {}
        entries = list(group.pending)
        releases = [(entry.stored.size, entry.stored.on_disk) for entry in entries]

        # 持有全局预算锁完成整个补计: 暂算的申请/释放全部为同步操作,
        # 组锁 + 预算锁均不中途让出, 同组查询只能看到补计前/后的完整快照;
        # 其他组只是暂时无法申请预算, 已缓存集合的读取/查询不受影响。
        async with self.budget.locked():
            for entry in entries:
                set_bytes = entry.stored.read()
                group.backfill_read_bytes += len(set_bytes)
                # 暂存的是完整集合字节 (含 4B 集合头), 取正文解析
                _set_id, _set_len = struct.unpack_from("!HH", set_bytes, 0)
                payload = set_bytes[ipfix.SET_HEADER_LEN:]
                record_count = len(payload) // ipfix.RECORD_LEN
                try:
                    async with self.budget.intermediate_scope(
                        record_count * INTERMEDIATE_BYTES_PER_RECORD
                    ):
                        records = ipfix.parse_records(payload, group.template)
                        new_egress = [
                            e
                            for e in {r.egress for r in records}
                            if e not in group.egress_bytes and e not in staged
                        ]
                        async with self.budget.intermediate_scope(
                            len(new_egress) * INTERMEDIATE_BYTES_PER_EGRESS
                        ):
                            for rec in records:
                                staged[rec.egress] = (
                                    staged.get(rec.egress, 0) + rec.octets
                                )
                except OverLimit:
                    group.over_limit_drops += 1
                    group.incomplete = True

            # 统一归还正文占用 (同步, 无中途 await)
            total_release = sum(size for size, _ in releases)
            disk_release = sum(size for size, on_disk in releases if on_disk)
            self.budget.current_bytes -= total_release
            self.budget.memory_bytes -= total_release - disk_release
            self.budget.disk_bytes -= disk_release

            # 一次性原子提交补计结果
            for egress, octets in staged.items():
                group.egress_bytes[egress] = (
                    group.egress_bytes.get(egress, 0) + octets
                )

        for entry in entries:
            self.store.delete(entry.stored)
        group.pending_bytes = 0
        group.pending.clear()
        group.status = ACTIVE_STATUS
        group.updated_at = time.time()

    # ------------------------------------------------------------------ #
    # 查询 / 管理
    # ------------------------------------------------------------------ #

    async def query(
        self, src_ip: str, src_port: int, domain_id: int, template_id: int
    ) -> dict | None:
        key = self.group_key(src_ip, src_port, domain_id, template_id)
        group = self.groups.get(key)
        if group is None:
            return None
        async with self._lock_for(key):
            result = group.summary()
            result["global_budget"] = self.budget.snapshot()
            return result

    def snapshot(self) -> dict:
        return {
            "global_budget": self.budget.snapshot(),
            "malformed_datagrams": self.malformed_datagrams,
            "group_count": len(self.groups),
            "groups": [g.summary() for g in sorted(self.groups.values(), key=lambda x: x.key)],
        }

    async def set_limit(self, limit_bytes: int) -> None:
        async with self.budget.locked():
            self.budget.limit_bytes = max(0, int(limit_bytes))

    async def reset(self) -> None:
        for key in list(self.groups.keys()):
            self.store.delete_group(key)
        self.groups.clear()
        self._group_locks.clear()
        self._order = 0
        self.malformed_datagrams = 0
        self._seen_datagrams.clear()
        async with self.budget.locked():
            self.budget.reset_counters()
