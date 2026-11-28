"""一报多集合编解码自测: 多数据集合、模板+数据混载、畸形整报拒绝、单集合兼容。"""

import pytest

from app import ipfix


def test_multi_data_sets_roundtrip():
    set1 = ipfix.encode_data_set([(1, 2, 100), (3, 4, 200)], "A", 256)
    set2 = ipfix.encode_data_set([(5, 6, 300)], "B", 257)
    raw = ipfix.encode_message([set1, set2], observation_domain_id=8)
    parsed = ipfix.parse_message(raw)
    assert parsed.kind == "multi"
    assert parsed.observation_domain_id == 8
    assert len(parsed.sets) == 2
    assert [s.set_id for s in parsed.sets] == [256, 257]
    assert all(s.kind == "data" for s in parsed.sets)
    # 各集合正文可按偏移原样切回
    p1 = ipfix.set_payload_bytes(raw, parsed.sets[0])
    p2 = ipfix.set_payload_bytes(raw, parsed.sets[1])
    assert len(p1) == 32 and len(p2) == 16
    recs1 = ipfix.parse_records(p1, ipfix.build_template("A", 256))
    recs2 = ipfix.parse_records(p2, ipfix.build_template("B", 257))
    assert recs1[1] == ipfix.DataRecord(3, 4, 200)
    assert recs2[0].egress == 6


def test_template_and_data_mixed_in_one_datagram():
    tset = ipfix.encode_template_set("A", 256)
    dset = ipfix.encode_data_set([(1, 9, 777)], "A", 256)
    raw = ipfix.encode_message([tset, dset], observation_domain_id=3)
    parsed = ipfix.parse_message(raw)
    assert parsed.kind == "multi"
    kinds = [s.kind for s in parsed.sets]
    assert kinds == ["template", "data"]
    assert parsed.sets[0].template.template_id == 256
    assert parsed.sets[0].template.variant == "A"


def test_two_template_sets_in_one_datagram():
    raw = ipfix.encode_message(
        [ipfix.encode_template_set("A", 256), ipfix.encode_template_set("B", 300)],
        observation_domain_id=1,
    )
    parsed = ipfix.parse_message(raw)
    assert len(parsed.sets) == 2
    assert parsed.sets[1].template.variant == "B"


def test_single_set_datagram_still_parses_as_legacy_kind():
    raw = ipfix.encode_template("A", observation_domain_id=1)
    parsed = ipfix.parse_message(raw)
    assert parsed.kind == "template" and parsed.template_id == 256
    raw2 = ipfix.encode_data([(1, 2, 3)], "A", observation_domain_id=1)
    assert ipfix.parse_message(raw2).kind == "data"


@pytest.mark.parametrize(
    "mutator",
    [
        # 集合长度声明超出报文边界
        lambda b: b[:18] + (len(b) - 16 + 99).to_bytes(2, "big") + b[20:],
        # 数据集合正文不是 16 的整数倍
        lambda b: b[:16] + (256).to_bytes(2, "big") + (5).to_bytes(2, "big") + b"\x00" * 5,
        # 集合头被截断
        lambda b: b[:18],
        # 集合长度短于集合头
        lambda b: b[:16] + (2).to_bytes(2, "big") + b[18:],
        # 未知集合 ID (3..255)
        lambda b: b[:16] + (3).to_bytes(2, "big") + (20).to_bytes(2, "big") + b[20:36],
    ],
)
def test_any_malformed_set_rejects_whole_datagram(mutator):
    set1 = ipfix.encode_data_set([(1, 2, 100)], "A", 256)
    set2 = ipfix.encode_data_set([(1, 2, 100)], "A", 257)
    raw = ipfix.encode_message([set1, set2], observation_domain_id=1)
    with pytest.raises(ipfix.IpfixError):
        ipfix.parse_message(mutator(bytearray(raw)))


def test_bad_template_field_order_rejected():
    # 手工拼一个字段顺序不符合 A/B 的模板集合
    record = (256).to_bytes(2, "big") + (3).to_bytes(2, "big")
    for ie, ln in [(10, 4), (2, 8), (14, 4)]:  # 顺序错误
        record += ie.to_bytes(2, "big") + ln.to_bytes(2, "big")
    tset = (2).to_bytes(2, "big") + (4 + len(record)).to_bytes(2, "big") + record
    raw = ipfix.encode_message([tset], observation_domain_id=1)
    with pytest.raises(ipfix.IpfixError):
        ipfix.parse_message(raw)


def test_message_length_field_must_match():
    raw = ipfix.encode_message(
        [ipfix.encode_data_set([(1, 2, 3)], "A", 256)], observation_domain_id=1
    )
    with pytest.raises(ipfix.IpfixError):
        ipfix.parse_message(raw + b"\x00")
