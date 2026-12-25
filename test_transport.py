import unittest
from pathlib import Path

from model import DiscreteComplexPhysicalAI, Symbol
from transport import (
    FULL_FRAME_SIZE,
    FrameStreamParser,
    LoopbackBus,
    UDPStateLink,
    UnitCommNode,
    decode_any_frame,
    encode_adaptive_frame,
)


class TransportTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parent
        self.param_path = root / "params" / "example.dcp"

    def test_adaptive_frame_selection(self):
        base = [Symbol(0, 1)] * 256
        sparse = list(base)
        sparse[3] = Symbol(4, 2)
        sparse[100] = Symbol(9, 3)
        kind_s, frame_s = encode_adaptive_frame(base, sparse, sequence=1, timestamp_ms=10)
        self.assertEqual(kind_s, "DD")
        self.assertLess(len(frame_s), FULL_FRAME_SIZE)
        d_kind, seq, ts, state = decode_any_frame(frame_s, base_state=base)
        self.assertEqual((d_kind, seq, ts, state), ("DD", 1, 10, sparse))

        dense = [Symbol((i + 5) % 16, 1 + (i % 3)) for i in range(256)]
        kind_d, frame_d = encode_adaptive_frame(base, dense, sequence=2, timestamp_ms=20)
        self.assertEqual(kind_d, "DP")
        self.assertEqual(len(frame_d), FULL_FRAME_SIZE)
        d_kind2, seq2, ts2, state2 = decode_any_frame(frame_d)
        self.assertEqual((d_kind2, seq2, ts2, state2), ("DP", 2, 20, dense))

    def test_stream_parser_resync_and_partial_reads(self):
        base = [Symbol(i % 16, i % 4) for i in range(256)]
        nxt = list(base)
        nxt[10] = Symbol((nxt[10].phase + 1) % 16, 2)
        _, f1 = encode_adaptive_frame(None, base, sequence=10, timestamp_ms=100)
        _, f2 = encode_adaptive_frame(base, nxt, sequence=11, timestamp_ms=110)

        # Leading garbage + corrupted byte inside bogus frame + partial split
        stream = b"\x00\xFF\x12noise" + f1 + f2
        parser = FrameStreamParser()
        got = []
        for idx in range(0, len(stream), 17):
            got.extend(parser.feed(stream[idx : idx + 17]))
        self.assertEqual(len(got), 2)
        self.assertEqual(got[0][0:3], ("DP", 10, 100))
        self.assertEqual(got[0][3], base)
        self.assertEqual(got[1][0:3], ("DD", 11, 110))
        self.assertEqual(got[1][3], nxt)
        self.assertGreater(parser.resync_bytes, 0)

    def test_loopback_fault_injection_and_watchdog(self):
        m_tx = DiscreteComplexPhysicalAI.load(self.param_path, use_int_quantizer=True)
        m_rx = DiscreteComplexPhysicalAI.load(self.param_path, use_int_quantizer=True)
        tx = UnitCommNode("tx", m_tx, adaptive_delta=False, watchdog_timeout_ms=50)
        rx = UnitCommNode("rx", m_rx, adaptive_delta=False, watchdog_timeout_ms=50)
        bus = LoopbackBus(flip_every=2)

        for tick in range(4):
            m_tx.step([Symbol((tick + c) % 16, 2) for c in range(32)])
            bus.send(tx.build_tx_frame(timestamp_ms=tick * 10))
            for raw in bus.recv_all():
                rx.receive_frame(raw, now_ms=tick * 10)

        self.assertEqual(tx.stats.sent_frames, 4)
        self.assertEqual(rx.stats.received_frames, 2)
        self.assertEqual(rx.stats.crc_errors, 2)
        self.assertFalse(rx.check_watchdog(now_ms=40))
        self.assertTrue(rx.check_watchdog(now_ms=200))
        self.assertEqual(rx.stats.watchdog_trips, 1)
        self.assertTrue(rx.in_safe_state)

    def test_udp_local_round_trip(self):
        m_tx = DiscreteComplexPhysicalAI.load(self.param_path, use_int_quantizer=True)
        m_rx = DiscreteComplexPhysicalAI.load(self.param_path, use_int_quantizer=True)
        tx_node = UnitCommNode("tx", m_tx)
        rx_node = UnitCommNode("rx", m_rx)

        with UDPStateLink() as sock_rx, UDPStateLink(remote_addr=sock_rx.address) as sock_tx:
            m_tx.step([Symbol(c % 16, 2) for c in range(32)])
            frame = tx_node.build_tx_frame(timestamp_ms=1234)
            try:
                sock_tx.send(frame)
            except PermissionError:
                self.skipTest("UDP send not permitted in this environment")
            packet = sock_rx.recv()
            self.assertIsNotNone(packet)
            assert packet is not None
            raw, _sender = packet
            decoded = rx_node.receive_frame(raw, now_ms=1234)
            self.assertEqual(decoded, m_tx.state)
            self.assertEqual(rx_node.stats.received_frames, 1)
            self.assertEqual(rx_node.stats.crc_errors, 0)


if __name__ == "__main__":
    unittest.main()
