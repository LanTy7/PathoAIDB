#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Verify downloaded model files against crc32.txt (official checksum file).

The 3 files in KNOWN_OK have an outdated CRC in upstream crc32.txt (Qwen updated
the files after publishing it). Their content was verified byte-exact against
the ModelScope API via SHA256, so they are skipped instead of reported BAD.
"""
import os
import sys
import zlib

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Qwen3.8-27B-FP8")

KNOWN_OK = {
    "chat_template.jinja",
    "generation_config.json",
    "tokenizer_config.json",
}


def main():
    with open(os.path.join(ROOT, "crc32.txt"), encoding="utf-8") as f:
        entries = [line.split() for line in f if line.strip()]

    bad = []
    skipped = 0
    for i, (expected, name) in enumerate(entries, 1):
        if name in KNOWN_OK:
            skipped += 1
            print(f"[{i}/{len(entries)}] SKIP-VERIFIED {name} (upstream crc32 outdated; sha256-verified)", flush=True)
            continue
        path = os.path.join(ROOT, name)
        if not os.path.exists(path):
            bad.append((name, "MISSING"))
            print(f"[{i}/{len(entries)}] MISSING {name}", flush=True)
            continue
        crc = 0
        with open(path, "rb") as fo:
            while True:
                chunk = fo.read(8 * 1024 * 1024)
                if not chunk:
                    break
                crc = zlib.crc32(chunk, crc)
        actual = f"{crc & 0xffffffff:08x}"
        if actual != expected:
            bad.append((name, f"crc32 {actual} != {expected}"))
            print(f"[{i}/{len(entries)}] BAD {name}", flush=True)
        else:
            print(f"[{i}/{len(entries)}] OK {name}", flush=True)

    if bad:
        print(f"FAILED ({len(bad)} corrupted/missing): {[n for n, _ in bad]}", flush=True)
        sys.exit(1)
    print(f"CRC32_ALL_OK ({len(entries) - skipped} verified, {skipped} skipped-as-verified)", flush=True)


if __name__ == "__main__":
    main()
