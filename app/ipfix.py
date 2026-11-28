"""IPFIX v10 编解码。

约束 (按题目):
  * 一份 UDP 报文可携带一个或多个集合 (模板集合/数据集合可混载),
    同时兼容早期"每报只携带一个集合"的报文。
  * 两种模板仅交换 ingress/egress 字段顺序, 均为 4 字节, 末尾流量字节数为 8 字节:
        模板 A: ingressInterface(10,4) -> egressInterface(14,4) -> octetDeltaCount(2,8)
        模板 B: egressInterface(14,4) -> ingressInterface(10,4) -> octetDeltaCount(2,8)
  * 每条数据记录固定 16 字节, 按对应模板的字段顺序排列。
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

IPFIX_VERSION = 10
HEADER_LEN = 16
SET_HEADER_LEN = 4
TEMPLATE_SET_ID = 2
TEMPLATE_RECORD_HEADER_LEN = 4  # template id + field count
FIELD_SPEC_LEN = 4

# 信息单元: (信息单元号, 字段长度)
FIELD_INGRESS = (10, 4)
FIELD_EGRESS = (14, 4)
FIELD_OCTETS = (2, 8)

# 模板变体: 名称 -> 字段顺序
TEMPLATE_FIELDS: dict[str, list[tuple[int, int]]] = {
    "A": [FIELD_INGRESS, FIELD_EGRESS, FIELD_OCTETS],
    "B": [FIELD_EGRESS, FIELD_INGRESS, FIELD_OCTETS],
}
DEFAULT_TEMPLATE_ID = 256
RECORD_LEN = 16  # 4 + 4 + 8


class IpfixError(ValueError):
    """报文格式不符合本演示约定。"""


@dataclass(frozen=True)
class Template:
    template_id: int
    variant: str  # "A" / "B"
    # 字段信息单元号的顺序
    fields: tuple[tuple[int, int], ...]

    @property
    def record_len(self) -> int:
        return sum(length for _, length in self.fields)

    def offset_of(self, ie_id: int) -> int:
        offset = 0
        for ident, length in self.fields:
            if ident == ie_id:
                return offset
            offset += length
        raise IpfixError(f"模板 {self.template_id} 缺少信息单元 {ie_id}")


@dataclass(frozen=True)
class DataRecord:
    ingress: int
    egress: int
    octets: int


@dataclass(frozen=True)
class ParsedSet:
    """报文中的一个集合 (解析后的结构信息, 正文仍从原报文按偏移切片)。"""

    offset: int           # 集合头在报文中的起始偏移
    set_id: int           # 模板集合为 2, 数据集合为模板号
    kind: str             # "template" / "data"
    set_len: int          # 集合在线总长度 (含 4 字节集合头)
    template: Template | None = None

    @property
    def payload_offset(self) -> int:
        return self.offset + SET_HEADER_LEN

    @property
    def payload_len(self) -> int:
        return self.set_len - SET_HEADER_LEN


@dataclass(frozen=True)
class ParsedMessage:
    kind: str  # "template" / "data" / "multi"
    observation_domain_id: int
    template_id: int = 0
    template: Template | None = None
    records: tuple[DataRecord, ...] = ()
    sets: tuple[ParsedSet, ...] = field(default_factory=tuple)


# --------------------------------------------------------------------------- #
# 编码
# --------------------------------------------------------------------------- #


def build_template(variant: str, template_id: int = DEFAULT_TEMPLATE_ID) -> Template:
    try:
        fields = tuple(TEMPLATE_FIELDS[variant])
    except KeyError as exc:
        raise IpfixError(f"未知模板变体: {variant!r}, 仅支持 A/B") from exc
    return Template(template_id=template_id, variant=variant, fields=fields)


def _message_header(length: int, export_time: int, sequence: int, domain_id: int) -> bytes:
    return struct.pack("!HHIII", IPFIX_VERSION, length, export_time, sequence, domain_id)


def encode_template_set(variant: str, template_id: int = DEFAULT_TEMPLATE_ID) -> bytes:
    """编码一个完整的模板集合字节 (含 4 字节集合头, 一个模板记录)。"""

    template = build_template(variant, template_id)
    record = struct.pack("!HH", template.template_id, len(template.fields))
    for ie_id, ie_len in template.fields:
        record += struct.pack("!HH", ie_id, ie_len)
    set_len = SET_HEADER_LEN + len(record)
    return struct.pack("!HH", TEMPLATE_SET_ID, set_len) + record


def encode_data_set(
    records: list[DataRecord] | list[tuple[int, int, int]],
    variant: str,
    template_id: int = DEFAULT_TEMPLATE_ID,
) -> bytes:
    """编码一个完整的数据集合字节 (含 4 字节集合头)。

    records 元素按 (ingress, egress, octets) 给出, 编码顺序由模板变体决定。
    """

    if not records:
        raise IpfixError("数据集合至少需要一条记录")
    template = build_template(variant, template_id)
    ingress_off = template.offset_of(FIELD_INGRESS[0])
    egress_off = template.offset_of(FIELD_EGRESS[0])
    octets_off = template.offset_of(FIELD_OCTETS[0])

    body = bytearray()
    for rec in records:
        if isinstance(rec, DataRecord):
            ingress, egress, octets = rec.ingress, rec.egress, rec.octets
        else:
            ingress, egress, octets = rec
        wire = bytearray(template.record_len)
        struct.pack_into("!I", wire, ingress_off, ingress)
        struct.pack_into("!I", wire, egress_off, egress)
        struct.pack_into("!Q", wire, octets_off, octets)
        body.extend(wire)

    set_len = SET_HEADER_LEN + len(body)
    return struct.pack("!HH", template_id, set_len) + bytes(body)


def encode_message(
    sets: list[bytes] | tuple[bytes, ...],
    observation_domain_id: int,
    *,
    export_time: int = 0,
    sequence: int = 0,
) -> bytes:
    """把一个或多个已编码集合封装成一份完整 IPFIX 报文。"""

    if not sets:
        raise IpfixError("报文至少需要一个集合")
    body = b"".join(sets)
    msg_len = HEADER_LEN + len(body)
    if msg_len > 0xFFFF:
        raise IpfixError(f"IPFIX 报文总长 {msg_len} 超过 16 位长度字段上限 65535")
    return (
        _message_header(msg_len, export_time, sequence, observation_domain_id) + body
    )


def encode_template(
    variant: str,
    observation_domain_id: int,
    *,
    template_id: int = DEFAULT_TEMPLATE_ID,
    export_time: int = 0,
    sequence: int = 0,
) -> bytes:
    """编码一份只含一个模板集合 (一个模板记录) 的 IPFIX 报文。"""

    return encode_message(
        [encode_template_set(variant, template_id)],
        observation_domain_id,
        export_time=export_time,
        sequence=sequence,
    )


def encode_data(
    records: list[DataRecord] | list[tuple[int, int, int]],
    variant: str,
    observation_domain_id: int,
    *,
    template_id: int = DEFAULT_TEMPLATE_ID,
    export_time: int = 0,
    sequence: int = 0,
) -> bytes:
    """编码一份只含一个数据集合的 IPFIX 报文。"""

    return encode_message(
        [encode_data_set(records, variant, template_id)],
        observation_domain_id,
        export_time=export_time,
        sequence=sequence,
    )


# --------------------------------------------------------------------------- #
# 解码
# --------------------------------------------------------------------------- #


def _parse_template_set(payload: bytes, offset: int, template_id: int) -> ParsedSet:
    if len(payload) != TEMPLATE_RECORD_HEADER_LEN + 3 * FIELD_SPEC_LEN:
        raise IpfixError("本演示模板集合固定含一个 3 字段模板记录")
    _tid, field_count = struct.unpack_from("!HH", payload, 0)
    if field_count != 3:
        raise IpfixError("本演示模板固定含 3 个字段")
    fields: list[tuple[int, int]] = []
    for i in range(3):
        ie_id, ie_len = struct.unpack_from(
            "!HH", payload, TEMPLATE_RECORD_HEADER_LEN + i * FIELD_SPEC_LEN
        )
        fields.append((ie_id, ie_len))
    sig = tuple(fields)
    variant = next(
        (name for name, ordered in TEMPLATE_FIELDS.items() if tuple(ordered) == sig),
        None,
    )
    if variant is None:
        raise IpfixError(f"模板 {template_id} 字段顺序不符合 A/B 任一约定: {fields}")
    template = Template(template_id=template_id, variant=variant, fields=sig)
    return ParsedSet(
        offset=offset,
        set_id=TEMPLATE_SET_ID,
        kind="template",
        set_len=SET_HEADER_LEN + len(payload),
        template=template,
    )


def parse_message(data: bytes) -> ParsedMessage:
    """解析一份 IPFIX 报文; 支持单集合与一报多集合, 任一集合非法即抛 IpfixError。"""

    if len(data) < HEADER_LEN:
        raise IpfixError("报文短于 IPFIX 头 (16 字节)")
    version, msg_len, _export_time, _sequence, domain_id = struct.unpack_from(
        "!HHIII", data, 0
    )
    if version != IPFIX_VERSION:
        raise IpfixError(f"不是 IPFIX v10 报文: version={version}")
    if msg_len != len(data):
        raise IpfixError(f"报文头长度 {msg_len} 与实际字节数 {len(data)} 不一致")

    sets: list[ParsedSet] = []
    offset = HEADER_LEN
    while offset < len(data):
        if len(data) - offset < SET_HEADER_LEN:
            raise IpfixError("集合头被截断")
        set_id, set_len = struct.unpack_from("!HH", data, offset)
        if set_len < SET_HEADER_LEN:
            raise IpfixError(f"集合长度 {set_len} 短于集合头 (4 字节)")
        end = offset + set_len
        if end > len(data):
            raise IpfixError("集合长度超出报文边界")
        payload = data[offset + SET_HEADER_LEN : end]

        if set_id == TEMPLATE_SET_ID:
            if len(payload) < TEMPLATE_RECORD_HEADER_LEN:
                raise IpfixError("模板集合内容过短")
            template_id, _field_count = struct.unpack_from("!HH", payload, 0)
            sets.append(_parse_template_set(payload, offset, template_id))
        else:
            if set_id < 256:
                raise IpfixError(
                    f"数据集合的集合 ID 应为模板号 (>=256), 实际 {set_id}"
                )
            if len(payload) == 0 or len(payload) % RECORD_LEN != 0:
                raise IpfixError(
                    f"数据集合长度 {len(payload)} 不是记录长度 {RECORD_LEN} 的整数倍"
                )
            sets.append(
                ParsedSet(
                    offset=offset, set_id=set_id, kind="data", set_len=set_len
                )
            )
        offset = end

    if not sets:
        raise IpfixError("报文不含任何集合")

    if len(sets) == 1:
        only = sets[0]
        return ParsedMessage(
            kind=only.kind,
            observation_domain_id=domain_id,
            template_id=only.template.template_id
            if only.kind == "template"
            else only.set_id,
            template=only.template,
            sets=tuple(sets),
        )
    return ParsedMessage(
        kind="multi",
        observation_domain_id=domain_id,
        sets=tuple(sets),
    )


def parse_records(raw_set_payload: bytes, template: Template) -> tuple[DataRecord, ...]:
    """模板到达后, 用模板解析数据集合正文。"""

    if template.record_len != RECORD_LEN:
        raise IpfixError("记录长度应为 16 字节")
    ingress_off = template.offset_of(FIELD_INGRESS[0])
    egress_off = template.offset_of(FIELD_EGRESS[0])
    octets_off = template.offset_of(FIELD_OCTETS[0])
    count = len(raw_set_payload) // RECORD_LEN
    records: list[DataRecord] = []
    for i in range(count):
        base = i * RECORD_LEN
        ingress = struct.unpack_from("!I", raw_set_payload, base + ingress_off)[0]
        egress = struct.unpack_from("!I", raw_set_payload, base + egress_off)[0]
        octets = struct.unpack_from("!Q", raw_set_payload, base + octets_off)[0]
        records.append(DataRecord(ingress=ingress, egress=egress, octets=octets))
    return tuple(records)


def set_payload_of(data: bytes) -> bytes:
    """取出(单集合报文)数据集合的正文 (去掉 IPFIX 头与集合头), 供补计时原样读取。"""

    set_id, set_len = struct.unpack_from("!HH", data, HEADER_LEN)
    if set_id < 256:
        raise IpfixError("该报文不是数据集合")
    return data[HEADER_LEN + SET_HEADER_LEN : HEADER_LEN + set_len]


def set_bytes_of(data: bytes, parsed_set: ParsedSet) -> bytes:
    """按解析结果从原报文中切出完整集合字节 (含集合头)。"""

    return data[parsed_set.offset : parsed_set.offset + parsed_set.set_len]


def set_payload_bytes(data: bytes, parsed_set: ParsedSet) -> bytes:
    """按解析结果从原报文中切出数据集合正文 (不含集合头)。"""

    return data[parsed_set.payload_offset : parsed_set.offset + parsed_set.set_len]
