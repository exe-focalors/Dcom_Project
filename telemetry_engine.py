"""
Mini ISRO Ground Station - Core Telemetry Engine
==================================================
Generates simulated satellite telemetry packets, modulates them using
BPSK or QPSK, passes them through an AWGN channel, then receives,
demodulates, CRC-checks, and decodes them back into readable telemetry.

CHANGELOG
---------
v1.0 (2026-08-09) - Initial version.
    - TelemetryPacket: struct-based packet with header + payload + CRC32
    - Modulator/Demodulator: BPSK and QPSK with AWGN channel (Eb/N0 in dB)
    - GroundStationReceiver: full RX chain (demod -> bytes -> CRC -> decode)
    - Simulation harness: runs N packets at a given SNR, reports BER,
      packet loss, and CRC error stats; prints decoded telemetry live.

USAGE
-----
    python telemetry_engine.py                  # default demo run
    python telemetry_engine.py --mod qpsk --snr 6 --packets 20
"""

from __future__ import annotations

import argparse
import struct
import time
import zlib
import random
from dataclasses import dataclass, field
from typing import Optional, Literal

import numpy as np

# =========================================================================
# 1. TELEMETRY PACKET
# =========================================================================
# Packet layout (all big-endian, packed with struct):
#   sync_word   : 2 bytes  (0xAA55) - frame sync marker
#   sat_id      : 1 byte   - satellite ID (0-255)
#   seq_num     : 2 bytes  - packet sequence number
#   timestamp   : 4 bytes  - unix timestamp (uint32)
#   battery_pct : 1 byte   - battery percentage (0-100)
#   temperature : 2 bytes  - temperature in centi-degrees C (signed, /100)
#   voltage_mv  : 2 bytes  - bus voltage in millivolts
#   signal_dbm  : 1 byte   - signal strength, offset by +150 (so 0-255 -> -150..105 dBm)
#   latitude    : 4 bytes  - float32, degrees
#   longitude   : 4 bytes  - float32, degrees
#   status_flag : 1 byte   - bitfield (bit0: low_battery, bit1: overheat, bit2: comms_degraded)
#   crc32       : 4 bytes  - CRC32 of everything above
#
# Total payload (pre-CRC): 24 bytes | Total packet: 28 bytes

_PACKET_FMT = ">2sBHIB h H B ff B"   # struct format for the pre-CRC fields
_SYNC_WORD = b"\xAA\x55"


@dataclass
class TelemetryPacket:
    sat_id: int
    seq_num: int
    timestamp: int
    battery_pct: int
    temperature_c: float
    voltage_mv: int
    signal_dbm: int
    latitude: float
    longitude: float
    status_flag: int = 0

    # -- flag helpers ----------------------------------------------------
    FLAG_LOW_BATTERY = 0b001
    FLAG_OVERHEAT = 0b010
    FLAG_COMMS_DEGRADED = 0b100

    def compute_flags(self) -> int:
        flag = 0
        if self.battery_pct < 20:
            flag |= self.FLAG_LOW_BATTERY
        if self.temperature_c > 70 or self.temperature_c < -20:
            flag |= self.FLAG_OVERHEAT
        if self.signal_dbm < -110:
            flag |= self.FLAG_COMMS_DEGRADED
        return flag

    def to_bytes(self) -> bytes:
        self.status_flag = self.compute_flags()
        temp_centi = int(round(self.temperature_c * 100))
        sig_encoded = int(self.signal_dbm + 150)  # map -150..105 -> 0..255
        sig_encoded = max(0, min(255, sig_encoded))

        body = struct.pack(
            _PACKET_FMT,
            _SYNC_WORD,
            self.sat_id & 0xFF,
            self.seq_num & 0xFFFF,
            self.timestamp & 0xFFFFFFFF,
            self.battery_pct & 0xFF,
            temp_centi,
            self.voltage_mv & 0xFFFF,
            sig_encoded,
            self.latitude,
            self.longitude,
            self.status_flag & 0xFF,
        )
        crc = zlib.crc32(body) & 0xFFFFFFFF
        return body + struct.pack(">I", crc)

    @staticmethod
    def from_bytes(data: bytes) -> "DecodedPacket":
        """Parse raw bytes, verify CRC, return a DecodedPacket (crc_ok flag set)."""
        expected_len = struct.calcsize(_PACKET_FMT) + 4
        if len(data) != expected_len:
            return DecodedPacket(crc_ok=False, error="bad_length")

        body, crc_recv = data[:-4], struct.unpack(">I", data[-4:])[0]
        crc_calc = zlib.crc32(body) & 0xFFFFFFFF
        crc_ok = crc_calc == crc_recv

        try:
            (sync, sat_id, seq_num, timestamp, battery_pct, temp_centi,
             voltage_mv, sig_encoded, lat, lon, status_flag) = struct.unpack(_PACKET_FMT, body)
        except struct.error:
            return DecodedPacket(crc_ok=False, error="unpack_failed")

        if sync != _SYNC_WORD:
            return DecodedPacket(crc_ok=crc_ok, error="sync_mismatch")

        return DecodedPacket(
            crc_ok=crc_ok,
            sat_id=sat_id,
            seq_num=seq_num,
            timestamp=timestamp,
            battery_pct=battery_pct,
            temperature_c=temp_centi / 100.0,
            voltage_mv=voltage_mv,
            signal_dbm=sig_encoded - 150,
            latitude=lat,
            longitude=lon,
            status_flag=status_flag,
        )


@dataclass
class DecodedPacket:
    crc_ok: bool
    error: Optional[str] = None
    sat_id: int = 0
    seq_num: int = 0
    timestamp: int = 0
    battery_pct: int = 0
    temperature_c: float = 0.0
    voltage_mv: int = 0
    signal_dbm: int = 0
    latitude: float = 0.0
    longitude: float = 0.0
    status_flag: int = 0

    def flags_text(self) -> list[str]:
        flags = []
        if self.status_flag & TelemetryPacket.FLAG_LOW_BATTERY:
            flags.append("LOW_BATTERY")
        if self.status_flag & TelemetryPacket.FLAG_OVERHEAT:
            flags.append("OVERHEAT")
        if self.status_flag & TelemetryPacket.FLAG_COMMS_DEGRADED:
            flags.append("COMMS_DEGRADED")
        return flags


def generate_random_telemetry(sat_id: int, seq_num: int, prev: Optional[TelemetryPacket] = None) -> TelemetryPacket:
    """Generate a plausible telemetry sample, optionally random-walked from a previous packet."""
    if prev is None:
        battery = random.uniform(60, 100)
        temp = random.uniform(15, 35)
        voltage = random.uniform(3600, 4200)
        signal = random.uniform(-90, -60)
        lat = random.uniform(-51, 51)   # typical LEO inclination band
        lon = random.uniform(-180, 180)
    else:
        battery = min(100, max(0, prev.battery_pct - random.uniform(0, 0.5)))
        temp = prev.temperature_c + random.uniform(-2, 2)
        voltage = prev.voltage_mv + random.uniform(-30, 30)
        signal = prev.signal_dbm + random.uniform(-5, 5)
        lat = prev.latitude + random.uniform(-3, 3)
        lon = (prev.longitude + random.uniform(3, 6) + 180) % 360 - 180  # drift eastward, wrap

    return TelemetryPacket(
        sat_id=sat_id,
        seq_num=seq_num,
        timestamp=int(time.time()),
        battery_pct=int(battery),
        temperature_c=round(temp, 2),
        voltage_mv=int(voltage),
        signal_dbm=int(signal),
        latitude=round(lat, 4),
        longitude=round(lon, 4),
    )


# =========================================================================
# 2. MODULATION / CHANNEL / DEMODULATION
# =========================================================================

ModType = Literal["bpsk", "qpsk"]


def bytes_to_bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


def bits_to_bytes(bits: np.ndarray) -> bytes:
    # pad to multiple of 8
    pad = (-len(bits)) % 8
    if pad:
        bits = np.concatenate([bits, np.zeros(pad, dtype=bits.dtype)])
    return np.packbits(bits).tobytes()


def modulate(bits: np.ndarray, mod_type: ModType) -> np.ndarray:
    """Map bits to complex baseband symbols. BPSK: 1 bit/symbol. QPSK: 2 bits/symbol."""
    if mod_type == "bpsk":
        return (2 * bits.astype(np.float64) - 1) + 0j  # 0 -> -1, 1 -> +1

    # QPSK: pad bits to even length, split into I/Q pairs, Gray-mapped
    bits = bits.copy()
    if len(bits) % 2 != 0:
        bits = np.concatenate([bits, [0]])
    i_bits = bits[0::2]
    q_bits = bits[1::2]
    i = 2 * i_bits.astype(np.float64) - 1
    q = 2 * q_bits.astype(np.float64) - 1
    return (i + 1j * q) / np.sqrt(2)


def add_awgn(symbols: np.ndarray, ebn0_db: float, bits_per_symbol: int) -> np.ndarray:
    """Add complex AWGN noise for a target Eb/N0 (dB), given bits/symbol of the scheme."""
    ebn0_linear = 10 ** (ebn0_db / 10)
    # Es/N0 = Eb/N0 * bits_per_symbol ; symbol energy assumed ~1 (normalized constellations)
    esn0_linear = ebn0_linear * bits_per_symbol
    noise_power = 1.0 / esn0_linear
    noise = np.sqrt(noise_power / 2) * (
        np.random.randn(*symbols.shape) + 1j * np.random.randn(*symbols.shape)
    )
    return symbols + noise


def demodulate(symbols: np.ndarray, mod_type: ModType, n_bits: int) -> np.ndarray:
    """Hard-decision demodulation back to bits."""
    if mod_type == "bpsk":
        bits = (symbols.real > 0).astype(np.uint8)
        return bits[:n_bits]

    i_bits = (symbols.real > 0).astype(np.uint8)
    q_bits = (symbols.imag > 0).astype(np.uint8)
    bits = np.empty(len(symbols) * 2, dtype=np.uint8)
    bits[0::2] = i_bits
    bits[1::2] = q_bits
    return bits[:n_bits]


@dataclass
class ChannelStats:
    bits_sent: int = 0
    bit_errors: int = 0

    @property
    def ber(self) -> float:
        return self.bit_errors / self.bits_sent if self.bits_sent else 0.0


def transmit_packet(packet: TelemetryPacket, mod_type: ModType, ebn0_db: float,
                     stats: Optional[ChannelStats] = None) -> bytes:
    """Full TX->channel->RX bit path for one packet. Returns received raw bytes (may be corrupted)."""
    raw = packet.to_bytes()
    tx_bits = bytes_to_bits(raw)
    bits_per_symbol = 1 if mod_type == "bpsk" else 2

    tx_symbols = modulate(tx_bits, mod_type)
    rx_symbols = add_awgn(tx_symbols, ebn0_db, bits_per_symbol)
    rx_bits = demodulate(rx_symbols, mod_type, len(tx_bits))

    if stats is not None:
        stats.bits_sent += len(tx_bits)
        stats.bit_errors += int(np.sum(rx_bits != tx_bits))

    return bits_to_bytes(rx_bits)[: len(raw)]


# =========================================================================
# 3. GROUND STATION RECEIVER (simulation harness)
# =========================================================================

def run_simulation(n_packets: int = 20, mod_type: ModType = "bpsk", ebn0_db: float = 8.0,
                    sat_id: int = 1, seed: Optional[int] = None, verbose: bool = True):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    stats = ChannelStats()
    crc_pass = 0
    crc_fail = 0
    prev_packet: Optional[TelemetryPacket] = None
    log: list[DecodedPacket] = []

    for seq in range(n_packets):
        packet = generate_random_telemetry(sat_id, seq, prev_packet)
        prev_packet = packet

        rx_bytes = transmit_packet(packet, mod_type, ebn0_db, stats)
        decoded = TelemetryPacket.from_bytes(rx_bytes)
        log.append(decoded)

        if decoded.crc_ok:
            crc_pass += 1
        else:
            crc_fail += 1

        if verbose:
            if decoded.crc_ok:
                flags = ", ".join(decoded.flags_text()) or "NOMINAL"
                print(
                    f"[SEQ {decoded.seq_num:04d}] CRC_OK  "
                    f"Batt={decoded.battery_pct:3d}%  Temp={decoded.temperature_c:6.2f}C  "
                    f"V={decoded.voltage_mv:5d}mV  Sig={decoded.signal_dbm:4d}dBm  "
                    f"Lat={decoded.latitude:7.2f} Lon={decoded.longitude:7.2f}  [{flags}]"
                )
            else:
                print(f"[SEQ {seq:04d}] CRC_FAIL  reason={decoded.error or 'crc_mismatch'} - packet discarded")

    packet_loss_pct = 100 * crc_fail / n_packets if n_packets else 0.0

    print("\n--- Simulation Summary ---")
    print(f"Modulation      : {mod_type.upper()}")
    print(f"Eb/N0           : {ebn0_db} dB")
    print(f"Packets sent    : {n_packets}")
    print(f"CRC pass/fail   : {crc_pass}/{crc_fail}")
    print(f"Packet loss     : {packet_loss_pct:.2f}%")
    print(f"Bit Error Rate  : {stats.ber:.6e}")

    return {
        "log": log,
        "ber": stats.ber,
        "packet_loss_pct": packet_loss_pct,
        "crc_pass": crc_pass,
        "crc_fail": crc_fail,
    }


# =========================================================================
# 4. CLI ENTRY POINT
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="Mini ISRO Ground Station - Telemetry Engine Demo")
    parser.add_argument("--mod", choices=["bpsk", "qpsk"], default="bpsk", help="Modulation scheme")
    parser.add_argument("--snr", type=float, default=8.0, help="Eb/N0 in dB")
    parser.add_argument("--packets", type=int, default=20, help="Number of packets to simulate")
    parser.add_argument("--sat-id", type=int, default=1, help="Satellite ID")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    args = parser.parse_args()

    run_simulation(
        n_packets=args.packets,
        mod_type=args.mod,
        ebn0_db=args.snr,
        sat_id=args.sat_id,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()