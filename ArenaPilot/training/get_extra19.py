"""Fetch the extra 1.9 tables and deck manifest, without media."""
import json,urllib.request as ur,hashlib,concurrent.futures, time
from pathlib import Path
dest=Path('aligned19');dest.mkdir(exist_ok=True)
repo="azygod/clash-royale-aligned-replays"
sha="a87122814a8f4ff36e85e69da608f1cfdb6028f7"
items=json.load(ur.urlopen('https://huggingface.co/api/datasets/'+repo+'/tree/'+sha+'?recursive=true',timeout=30))
def get(item):
 path=item['path']
 if not path.endswith('.parquet'): return
 file=dest/(path.split('/')[1]+'_'+Path(path).name)
 for i in range(3):
  try:
   if not file.exists() or hashlib.sha256(file.read_bytes()).hexdigest()!=item['lfs']['oid']:
    raw=ur.urlopen('https://huggingface.co/datasets/'+repo+'/resolve/'+sha+'/'+path,timeout=60).read()
    assert hashlib.sha256(raw).hexdigest()==item['lfs']['oid']
    file.write_bytes(raw)
   return
  except Exception as e:
   if i==2:raise
   time.sleep(i+1)
with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(get,items))
assert len(list(dest.glob("*.parquet")))==34
url='https://huggingface.co/datasets/josefbednar/alphaclash-replays/resolve/cfcf165fa6fb0499aa75b49fc5936efec556ca61/manifest.jsonl'
raw=ur.urlopen(url,timeout=60).read()
assert hashlib.sha256(raw).hexdigest()=="3b535f6f5971b7ebf7ffeada68be94b86985cacce3ef7a45710aca7ae7fda59c"
Path('decks19.jsonl').write_bytes(raw)
print('deck rows',len(raw.splitlines()))
