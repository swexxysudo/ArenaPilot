"""Build the offline catalogue. The project already ships the processed facts."""
import json, re, sys
from pathlib import Path
from urllib.request import urlopen
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from royalbot.cards import _CARDS, ru
from royalbot.hand import COSTS

SOURCE = "https://raw.githubusercontent.com/Pbatch/ClashRoyaleBuildABot/e608fa5a4940b5d3096992fe44057e69584dc858/clashroyalebuildabot/data/game_data.json"
API = "https://clash-royale.fandom.com/ru/api.php?action=query&format=json&"
ROOT = Path(__file__).resolve().parents[1]/"royalbot"/"data"

def read(folder,name,url):
    file=folder/name
    if not file.exists():
        with urlopen(url,timeout=30) as resp:
            file.write_bytes(resp.read())
    return json.loads(file.read_bytes())

def build(folder):
    folder.mkdir(exist_ok=True,parents=True)
    data = read(folder,'game_data.json',SOURCE)
    index=read(folder,'list.json', API+'list=allpages&aplimit=500')
    pages=index['query']['allpages']
    wiki={}
    for i in range(0,len(pages),30):
        ids='%7C'.join(str(p['pageid']) for p in pages[i:i+30])
        chunk=read(folder,f'wiki{i}.json',API+'prop=revisions&rvprop=timestamp%7Ccontent&pageids='+ids)
        for page in chunk['query']['pages'].values():
            wiki[page['title'].casefold()]=page
    def article(title):
        return wiki[title.casefold()]['revisions'][0]['*']
    def strip(slug):
        m=re.search(r'Земля\|\|([\d.]+)\|\|([\d.]+)\|\|', article(ru(slug)))
        return [float(v) for v in m.groups()]
    tower=article('Принцесса из башни')
    princess={int(h.replace(',','')):int(a) for h,a in re.findall(r'^[|]([\d,]+)\|\|(\d+)\|\|\d+',tower,re.M)}
    assert princess[3052]==109
    princess[4424]=158
    def scale(n):
        return n*data['multipliers'][10]//100 if n is not None else None
    def key(n):
        return n.replace('_','-')
    units={}
    for n,u in data['units'].items():
        units[key(n)]=dict(hp=scale(u['hitpoints']),shield=scale(u['shield_hitpoints']),
            damage=scale(u['damage']),interval=u['hit_speed'],reach=u['range'],first=u['first_hit'],
            flying=u['flying'],air=u['attacks_air'],ground=u['attacks_ground'],
            buildings=u['targets_only_buildings'],building=u['building'],
            splash=u['area_damage_radius'],death=scale(u['death_damage']))
    # Missing attacks and later releases from crtool (level 11). Ronin HP
    # and damage are also published on the Russian wiki.
    units['berserker']['damage']=102
    units['princess']['damage']=169
    units['furnace']['building']=False
    hp,attack=map(int,re.search(r'[|]11\s*\n[|](\d+)\|\|(\d+)',article('Ронин')).groups())
    for name,hp,damage,reach,interval,air in [
        ('ronin',hp,attack,1.2,1.3,False),('minion-giant',1817,153,4,1.7,True),
        ('barbarian-king',3520,384,1.6,1.5,False)]:
        units[name]=dict(hp=hp,damage=damage,interval=interval,reach=reach,first=None,
                         flying=air,air=False,ground=True,buildings=air,building=False)
    effects={'poison':(92,8),'earthquake':(81,3),'tornado':(84,2),'rage':(179,1),
             'goblin-curse':(35,6),'vines':(153,1),'void':(696,3)}
    cards={}
    for slug in _CARDS:
        raw=data['cards'].get(slug.replace('-','_') if slug!='mini-pekka' else 'minipekka',{})
        info=raw.get('spell',{})
        kind=raw.get('type','troop')
        if slug in ('spirit-empress','heal-spirit','furnace'):
            kind='troop'
        group=list(map(key,raw.get('units',[slug])))
        if slug=='giant-snowball':
            group=[]
        if slug=='spirit-empress':
            group.reverse()
        ref=wiki.get(ru(slug).casefold())
        damage,waves=effects.get(slug,(scale(info.get('damage')),info.get('waves',1)))
        cards[slug]=dict(title=ru(slug),wiki=ref['title'] if ref else None,
            cost=COSTS[slug],kind=kind,units=group,damage=damage,waves=waves,radius=info.get('radius'),
            path=strip(slug) if slug in ('the-log','barbarian-barrel') else None)
    catalog=dict(level=11,cards=cards,units=units,princess=princess,
                 wiki_pages=len(pages),source=SOURCE)
    print(len(pages),len(cards),sum(bool(c['wiki']) for c in cards.values()),princess)
    (ROOT/'catalog18.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=1),encoding='utf8')

if __name__=='__main__':
    build(Path(sys.argv[1]))
