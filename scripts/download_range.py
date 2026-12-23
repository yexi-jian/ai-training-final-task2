# -*- coding: utf-8 -*-
"""ModelScope 大文件并发 Range 下载，支持断点续传。

- 每 8MB 一个 chunk；
- 已完成 chunk 是非零数据，重新启动时扫描已写 chunk 作为已完成；
- 失败 chunk 自动重试，不会因一次 SSL/read timeout 丢掉整个任务。
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


def range_url(repo: str, filename: str) -> str:
    return f"https://modelscope.cn/models/{repo}/resolve/master/{filename}"


def get_size(url: str) -> int:
    for attempt in range(8):
        try:
            r = requests.get(url, headers={"Range": "bytes=0-0"}, timeout=(30, 120))
            r.raise_for_status()
            cr = r.headers.get("content-range", "")
            r.close()
            if "/" in cr:
                return int(cr.rsplit("/", 1)[-1])
        except Exception as exc:
            print("size retry", attempt, type(exc).__name__, flush=True)
            time.sleep(3 + attempt * 2)
    raise RuntimeError("cannot get file size: " + url)


def scan_done(path: Path, total: int, chunk: int) -> set[int]:
    if not path.exists() or path.stat().st_size != total:
        return set()
    done = set()
    with open(path, "rb") as f:
        for i, a in enumerate(range(0, total, chunk)):
            f.seek(a)
            data = f.read(min(chunk, total - a))
            if data != b"\0" * len(data):
                done.add(i)
    return done


def download_file(repo: str, filename: str, out_dir: Path, workers: int = 48, chunk_mb: int = 8) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    url = range_url(repo, filename)
    total = get_size(url)
    chunk = chunk_mb * 1024 * 1024
    n = (total + chunk - 1) // chunk
    if path.exists() and path.stat().st_size == total:
        done = scan_done(path, total, chunk)
    else:
        path.write_bytes(b"")
        with open(path, "r+b") as fh:
            fh.truncate(total)
        done = set()
    print(f"file {filename} total={total/1e9:.2f}GB chunks={n} done={len(done)} missing={n-len(done)}", flush=True)
    if len(done) == n:
        return path

    def fetch(i: int) -> int | None:
        a = i * chunk
        b = min(a + chunk, total) - 1
        for attempt in range(8):
            try:
                r = requests.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=(30, 300))
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                data = r.content
                if len(data) != b - a + 1:
                    raise RuntimeError(f"short {len(data)}")
                with open(path, "r+b") as f:
                    f.seek(a)
                    f.write(data)
                return i
            except Exception as exc:
                if attempt == 7:
                    print("chunk fail", i, type(exc).__name__, str(exc)[:100], flush=True)
                    return None
                time.sleep(min(2 ** attempt, 20))
        return None

    pending = [i for i in range(n) if i not in done]
    t0 = time.time()
    while pending:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(fetch, pending))
        new_done = [i for i in results if i is not None]
        done.update(new_done)
        pending = [i for i in range(n) if i not in done]
        elapsed = time.time() - t0
        print(f"{filename}: {len(done)}/{n} chunks ({len(done)*chunk/1e9:.2f}/{total/1e9:.2f}GB) "
              f"rate={len(new_done)*chunk/1024/1024/max(elapsed,1):.2f}MB/s left={len(pending)}", flush=True)
        if pending:
            time.sleep(5)
    print("done", filename, path, flush=True)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--chunk-mb", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out_dir)
    for f in args.files:
        download_file(args.repo, f, out, args.workers, args.chunk_mb)


if __name__ == "__main__":
    main()
