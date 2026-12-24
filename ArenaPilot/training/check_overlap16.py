"""Cross-check old selected game fingerprints against the new replay files."""
import concurrent.futures
import json
import hashlib
import sys
import tarfile
from pathlib import Path
from prepare16 import compact, IDS
import re
from collections import Counter

def check_file(path):
    return [record[0] for record in compact(path)]


def old_games(path):
    text = Path(__file__).with_name('prepare_games.py').read_text()
    def regex(name):
        return re.compile(text.split(name+" = re.compile(r'")[1].split("')")[0])
    markers = regex("MARKER")
    crowns = regex("CROWNS")
    # Read the known source of the base card sets as data in the parent interpreter.
    import ast
    tree = ast.parse((Path(__file__).resolve().parents[1]/"royalbot/tactics.py").read_text())
    def words(name):
        v = next(n.value for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],"id","")==name)
        return set(v.args[0].func.value.value.split()) if name=="SPELLS" else ast.literal_eval(v.right)
    anywhere = words("SPELLS") | words("ANYWHERE")
    seen=set()
    with tarfile.open(path,'r|gz') as f:
        for m in f:
            if not (m.isfile() and m.name.startswith("data/raw/") and m.name.endswith(".json") and m.size<1000000):
                continue
            try:
                h=json.load(f.extractfile(m)).get("payload",{}).get("html","")
            except (ValueError,AttributeError):
                continue
            if not isinstance(h,str):
                continue
            match=crowns.search(h)
            if not match or match[1]==match[2]:
                continue
            plays=markers.findall(h)
            if len(plays)<16 or len(plays)!=h.count('data-ability="0"') or any(c not in IDS for _,_,c,_,_ in plays):
                continue
            if max(int(t) for x,y,c,t,s in plays)>6400:
                continue
            votes = [int((int(y)>16000)!=(s=='o')) for x,y,c,t,s in plays if c not in anywhere]
            if not votes or .15 < sum(votes)/len(votes) < .85:
                continue
            digest=hashlib.sha256(str(sorted((int(t),c) for x,y,c,t,s in plays)).encode()).digest()
            bucket = int.from_bytes(digest[:4],"big")%10
            if max(len({c for x,y,c,t,s in plays if s==team}) for team in ('t','o'))!=8:
                continue
            if bucket>=8 and len({c for x,y,c,t,s in plays if s==('o' if match[2]>match[1] else 't')})!=8:
                continue
            seen.add(digest)
    return seen


if __name__=="__main__":
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        future=pool.submit(old_games,sys.argv[1])
        new=set()
        for result in pool.map(check_file,sorted(Path(sys.argv[2]).glob("*.parquet"))):
            new.update(result)
        old=future.result()
    print("old",len(old),"new",len(new),"overlap",len(new & old),"additional",len(new-old))
