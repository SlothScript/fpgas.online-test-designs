#!/usr/bin/env python3
"""Run the TinyStories decoder block on the Acorn's FPGA and check it.

Talks to designs/llm/gateware/llm_wb.sv over PCIe BAR0 (no kernel driver, no
litex_server): mmap /sys/bus/pci/devices/<bdf>/resource0, write the 832
pre-ln_1 residual words into the LLM window, pulse CTRL.start, wait for
STATUS.done, read the 832 outputs back and compare against expected.mem —
the same 832 values scripts/verify_tinystories_streaming_decoder_block.sh
matches bit for bit in Icarus against the GraphIR interpreter.

Run as root on the Pi the card is wired to:

    sudo python3 run_block.py --bdf 0001:01:00.0 \
        --input data/input.mem --expected data/expected.mem
"""

import argparse
import mmap
import os
import struct
import subprocess
import sys
import time

BAR_MAIN_RAM = 0x00000000  # BAR0 starts at main_ram's origin (0x40000000)
LLM_OFF = 0x10000          # the LLM window, 64 KiB in
CTRL = LLM_OFF + 0x0000
STATUS = LLM_OFF + 0x0004
IN_BASE = LLM_OFF + 0x1000
OUT_BASE = LLM_OFF + 0x2000
N = 13 * 64
WIDTH = 18
MASK = (1 << WIDTH) - 1


def load_mem(path):
    with open(path) as f:
        return [int(line, 16) for line in f if line.strip()]


def enable_bus(bdf):
    """Memory decode + bus master on, in case enumeration left them off."""
    try:
        cur = subprocess.check_output(["setpci", "-s", bdf, "COMMAND"], text=True).strip()
        want = int(cur, 16) | 0x0006  # Memory Space + Bus Master
        subprocess.run(["setpci", "-s", bdf, f"COMMAND={want:04x}"], check=True)
        print(f"PCI_COMMAND {cur} -> {want:04x}")
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        print(f"warning: could not set PCI_COMMAND ({e}); continuing")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bdf", default="0001:01:00.0")
    ap.add_argument("--input", default=os.path.join(os.path.dirname(__file__), "..", "data", "input.mem"))
    ap.add_argument("--expected", default=os.path.join(os.path.dirname(__file__), "..", "data", "expected.mem"))
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--no-check", action="store_true", help="run, but do not compare against expected.mem")
    args = ap.parse_args()

    if os.geteuid() != 0:
        sys.exit("run as root (mmap of the BAR needs it)")

    enable_bus(args.bdf)

    res = f"/sys/bus/pci/devices/{args.bdf}/resource0"
    with open(res, "r+b") as f:
        size = os.fstat(f.fileno()).st_size
        bar = mmap.mmap(f.fileno(), size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        print(f"BAR0 mapped: {size} bytes")

        def wr32(off, val):
            bar[off:off + 4] = struct.pack("<I", val & 0xFFFFFFFF)

        def rd32(off):
            return struct.unpack("<I", bar[off:off + 4])[0]

        status = rd32(STATUS)
        print(f"STATUS before: 0x{status:08x} (busy={status & 1} done={(status >> 1) & 1} ready={(status >> 2) & 1})")
        if not (status >> 2) & 1:
            sys.exit("engine not reporting start_ready — wrong bitstream?")

        inputs = load_mem(args.input)
        assert len(inputs) == N, len(inputs)
        t0 = time.time()
        for i, v in enumerate(inputs):
            wr32(IN_BASE + 4 * i, v)
        print(f"wrote {N} input words in {time.time() - t0:.3f}s")

        wr32(CTRL, 0x1)  # start
        t0 = time.time()
        while True:
            status = rd32(STATUS)
            if (status >> 1) & 1:
                break
            if time.time() - t0 > args.timeout:
                sys.exit(f"TIMEOUT after {args.timeout}s (STATUS=0x{status:08x})")
            time.sleep(0.001)
        elapsed = time.time() - t0
        print(f"done in {elapsed:.3f}s (STATUS=0x{status:08x})")

        outputs = [rd32(OUT_BASE + 4 * i) & MASK for i in range(N)]

    if args.no_check:
        print("outputs (first 8):", [f"{v:05x}" for v in outputs[:8]])
        return

    expected = load_mem(args.expected)
    assert len(expected) == N, len(expected)
    bad = [(i, outputs[i], expected[i]) for i in range(N) if outputs[i] != expected[i]]
    if bad:
        print(f"FAIL: {len(bad)}/{N} outputs differ (first 10):")
        for i, got, exp in bad[:10]:
            tok, lane = divmod(i, 64)
            print(f"  token {tok} lane {lane}: got {got:05x} expected {exp:05x}")
        sys.exit(1)
    print(f"PASS: all {N} outputs bit-exact vs expected.mem (the Icarus/GraphIR reference)")


if __name__ == "__main__":
    main()
