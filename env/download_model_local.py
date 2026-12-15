#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Direct downloader for Qwen/Qwen3.8-27B-FP8 from ModelScope resolve URLs.

Bypasses the modelscope SDK (its cache dir is blocked in sandbox).
Supports resume: re-running skips files already complete (size match).

用法（登录节点，建议直连不走代理）:
    env -u http_proxy -u https_proxy -u all_proxy python env/download_model_local.py
目标目录固定为项目根目录下的 Qwen3.8-27B-FP8/。
"""
import json
import os
import sys
import time
import urllib.request

MODEL_ID = "Qwen/Qwen3.8-27B-FP8"
BASE = f"https://modelscope.cn/models/{MODEL_ID}/resolve/master"
API = f"https://modelscope.cn/api/v1/models/{MODEL_ID}/repo/files?Recursive=true"
DEST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Qwen3.8-27B-FP8")


def list_files():
    req = urllib.request.Request(API, headers={"User-Agent": "Mozilla/5.0"})
    data = json.loads(urllib.request.urlopen(req, timeout=30).read())
    return [(f["Path"], f["Size"]) for f in data["Data"]["Files"] if f["Type"] == "blob"]


def fetch(path, size, max_attempts=12):
    dest = os.path.join(DEST, path)
    os.makedirs(os.path.dirname(dest) or DEST, exist_ok=True)
    for attempt in range(1, max_attempts + 1):
        try:
            existing = os.path.getsize(dest) if os.path.exists(dest) else 0
            headers = {"User-Agent": "Mozilla/5.0"}
            mode = "wb"
            if existing and existing < size:
                headers["Range"] = f"bytes={existing}-"
                mode = "ab"
            req = urllib.request.Request(f"{BASE}/{path}", headers=headers)
            with urllib.request.urlopen(req, timeout=180) as resp, open(dest, mode) as fo:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fo.write(chunk)
            if os.path.getsize(dest) == size:
                return True
            print(f"  size mismatch {path}: {os.path.getsize(dest)} != {size}, retrying", flush=True)
        except Exception as e:
            print(f"  attempt {attempt} failed {path}: {e}", flush=True)
            time.sleep(min(30, 3 * attempt))
    return False


def main():
    files = list_files()
    total = sum(s for _, s in files)
    print(f"{len(files)} files, total {total / 1024**3:.2f} GB -> {DEST}", flush=True)
    failed = []
    done_bytes = 0
    t0 = time.time()
    for i, (path, size) in enumerate(files, 1):
        dest = os.path.join(DEST, path)
        if os.path.exists(dest) and os.path.getsize(dest) == size:
            done_bytes += size
            print(f"[{i}/{len(files)}] SKIP (complete) {path}", flush=True)
            continue
        ok = fetch(path, size)
        if not ok:
            failed.append(path)
            print(f"[{i}/{len(files)}] FAILED {path}", flush=True)
        else:
            done_bytes += size
            rate = done_bytes / max(1, time.time() - t0) / 1024**2
            eta = (total - done_bytes) / max(0.1, rate) / 1024**2 / 60
            print(f"[{i}/{len(files)}] OK {path} ({size/1024**3:.2f} GB) "
                  f"progress {done_bytes/1024**3:.1f}/{total/1024**3:.1f} GB "
                  f"avg {rate:.1f} MB/s eta {eta:.0f} min", flush=True)
    if failed:
        print(f"FAILED_FILES: {failed}", flush=True)
        sys.exit(1)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
