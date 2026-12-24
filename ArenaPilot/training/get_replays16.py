"""Fetch only the replay tables. Verify each shard before using it."""
from pathlib import Path
import argparse, concurrent.futures, hashlib, re, time, urllib.request

SOURCES = [
    ("A1A2CV3/IL_Replay_1115", "90273c9116825a50c9f4bea0b643368cb77bff56"),
    ("VanguardX101/IL_Replay", "059d43a02138a34b1b3009cc2acc7630fb99a638"),
]


def download(job):
    url, dest, digest = job
    for attempt in range(5):
        try:
            if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == digest:
                return
            data = urllib.request.urlopen(url,timeout=60).read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Bad checksum {dest}")
            dest.write_bytes(data)
            return
        except (OSError,ValueError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    folder.mkdir(exist_ok=True,parents=True)
    jobs = []
    for i, (name,revision) in enumerate(SOURCES):
        prefix = f"https://huggingface.co/datasets/{name}/resolve/{revision}/"
        checksums = urllib.request.urlopen(prefix+"SHA256SUMS",timeout=30).read().decode()
        shards = re.findall(r'([a-f0-9]{64})\s+(replays/part-\d+\.parquet)',checksums)
        if not shards:
            raise ValueError(f"No replay shards in checksum list for {name}")
        for digest, path in shards:
            jobs.append((prefix+path, folder / f"{i}-{Path(path).name}",digest))
    print("shards",len(jobs),flush=True)
    jobs.sort(key=lambda j: j[1].name[2:])
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        for i,_ in enumerate(pool.map(download,jobs)):
            if (i+1)%10 == 0: print(i+1,flush=True)
    print("saved",sum(p.exists() for _,p,_ in jobs),flush=True)


if __name__ == "__main__":
    main()
