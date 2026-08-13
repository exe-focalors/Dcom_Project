"""
Mini ISRO Ground Station - Backend API Server
================================================
Flask REST API that wraps telemetry_engine.py and serves live simulated
satellite telemetry as JSON to the HTML/JS frontend (dashboard.html).

CHANGELOG
---------
v1.0 (2026-08-09) - Initial version.
    - POST /api/run_batch   - generate N packets through the TX/AWGN/RX chain
    - GET  /api/state       - return full current log + link stats
    - POST /api/reset       - clear session state, start a fresh pass
    - GET  /api/export      - download the full log as CSV
    - Also returns a sample of raw noisy I/Q symbols per batch, so the
      frontend can render a live constellation plot (the actual DSP
      signal, not a fake animation).

REQUIREMENTS
------------
    pip install flask flask-cors numpy

USAGE
-----
    python server.py
    (serves API on http://localhost:5000, dashboard.html fetches from it)

NOTE: telemetry_engine.py must be in the same folder as this file.
"""

from __future__ import annotations

import csv
import io
import time

import numpy as np
from flask import Flask, jsonify, request, send_file, Response
from flask_cors import CORS

from telemetry_engine import (
    ChannelStats,
    TelemetryPacket,
    bytes_to_bits,
    bits_to_bytes,
    modulate,
    add_awgn,
    demodulate,
    generate_random_telemetry,
)

app = Flask(__name__)
CORS(app)

# =========================================================================
# IN-MEMORY SESSION STATE (single ground-station session; fine for a
# local student project / demo — not multi-user safe)
# =========================================================================
STATE = {
    "log": [],            # list of decoded telemetry dicts (newest last)
    "prev_packet": None,
    "seq_counter": 0,
    "stats": ChannelStats(),
    "crc_pass": 0,
    "crc_fail": 0,
}


def reset_state():
    STATE["log"] = []
    STATE["prev_packet"] = None
    STATE["seq_counter"] = 0
    STATE["stats"] = ChannelStats()
    STATE["crc_pass"] = 0
    STATE["crc_fail"] = 0


def transmit_and_capture(packet, mod_type, ebn0_db, stats: ChannelStats):
    """Same TX->channel->RX path as telemetry_engine.transmit_packet, but
    also returns a sample of the noisy RX symbols for the constellation plot."""
    raw = packet.to_bytes()
    tx_bits = bytes_to_bits(raw)
    bits_per_symbol = 1 if mod_type == "bpsk" else 2

    tx_symbols = modulate(tx_bits, mod_type)
    rx_symbols = add_awgn(tx_symbols, ebn0_db, bits_per_symbol)
    rx_bits = demodulate(rx_symbols, mod_type, len(tx_bits))

    stats.bits_sent += len(tx_bits)
    stats.bit_errors += int(np.sum(rx_bits != tx_bits))

    rx_bytes = bits_to_bytes(rx_bits)[: len(raw)]

    # sample up to 60 symbols so the constellation plot stays light on the wire
    sample_n = min(60, len(rx_symbols))
    idx = np.linspace(0, len(rx_symbols) - 1, sample_n).astype(int)
    symbol_sample = [{"i": float(rx_symbols[j].real), "q": float(rx_symbols[j].imag)} for j in idx]

    return rx_bytes, symbol_sample


def run_batch(sat_id: int, mod_type: str, ebn0_db: float, n: int):
    latest_symbols = []
    for _ in range(n):
        packet = generate_random_telemetry(sat_id, STATE["seq_counter"], STATE["prev_packet"])
        STATE["prev_packet"] = packet
        STATE["seq_counter"] += 1

        rx_bytes, symbol_sample = transmit_and_capture(packet, mod_type, ebn0_db, STATE["stats"])
        latest_symbols = symbol_sample  # keep only the most recent packet's symbols
        decoded = TelemetryPacket.from_bytes(rx_bytes)

        if decoded.crc_ok:
            STATE["crc_pass"] += 1
            STATE["log"].append({
                "seq_num": decoded.seq_num,
                "timestamp": decoded.timestamp,
                "battery_pct": decoded.battery_pct,
                "temperature_c": decoded.temperature_c,
                "voltage_mv": decoded.voltage_mv,
                "signal_dbm": decoded.signal_dbm,
                "latitude": decoded.latitude,
                "longitude": decoded.longitude,
                "flags": decoded.flags_text() or ["NOMINAL"],
                "crc_ok": True,
            })
        else:
            STATE["crc_fail"] += 1
            STATE["log"].append({
                "seq_num": STATE["seq_counter"] - 1,
                "timestamp": int(time.time()),
                "battery_pct": None,
                "temperature_c": None,
                "voltage_mv": None,
                "signal_dbm": None,
                "latitude": None,
                "longitude": None,
                "flags": [f"CRC_FAIL:{decoded.error or 'crc_mismatch'}"],
                "crc_ok": False,
            })

    return latest_symbols


def build_state_response(extra_symbols=None):
    total = STATE["crc_pass"] + STATE["crc_fail"]
    loss_pct = 100 * STATE["crc_fail"] / total if total else 0.0
    return {
        "log": STATE["log"],
        "crc_pass": STATE["crc_pass"],
        "crc_fail": STATE["crc_fail"],
        "packets_total": total,
        "packet_loss_pct": round(loss_pct, 2),
        "ber": STATE["stats"].ber,
        "symbols": extra_symbols or [],
    }


# =========================================================================
# ROUTES
# =========================================================================
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/api/run_batch", methods=["POST"])
def api_run_batch():
    body = request.get_json(force=True) or {}
    sat_id = int(body.get("sat_id", 1))
    mod_type = body.get("mod", "bpsk")
    ebn0_db = float(body.get("snr", 8.0))
    n = max(1, min(50, int(body.get("n", 5))))

    if mod_type not in ("bpsk", "qpsk"):
        return jsonify({"error": "mod must be 'bpsk' or 'qpsk'"}), 400

    symbols = run_batch(sat_id, mod_type, ebn0_db, n)
    return jsonify(build_state_response(symbols))


@app.route("/api/state", methods=["GET"])
def api_state():
    return jsonify(build_state_response())


@app.route("/api/reset", methods=["POST"])
def api_reset():
    reset_state()
    return jsonify(build_state_response())


@app.route("/api/export", methods=["GET"])
def api_export():
    buf = io.StringIO()
    fieldnames = ["seq_num", "timestamp", "battery_pct", "temperature_c",
                  "voltage_mv", "signal_dbm", "latitude", "longitude", "flags", "crc_ok"]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in STATE["log"]:
        r = dict(row)
        r["flags"] = "|".join(r["flags"])
        writer.writerow(r)

    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=telemetry_log.csv"},
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)