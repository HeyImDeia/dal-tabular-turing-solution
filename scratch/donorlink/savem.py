"""Saves every trained model with its settings and seeds under scratch/donorlink/mdl/<TAG>/ (backed up per upload). Trees: LightGBM text model, gzip. Networks: torch file. A run's command line, environment settings and package versions go to settings_<time>.json. Loading: lgb.Booster(model_str=gzip.open(f,'rt').read()); torch.load(f)."""
import os,sys,json,gzip,time
from pathlib import Path
D=Path('scratch/donorlink/mdl');KEYS=('MCS','RL','LR','NL','CS','MB','SEED0','NJ','FOLDS','SYN','SYNMIN','PFU','PSEUDO','K','HID','LAY','DO','DI','WD','BR','FT','QD','D','FOLD','BUD','VAL','EA','TPF','FL','CAP','INF','TP','C2','REPOFF','AUG','POOLSET','HALFDIR','VL','G5FILE','G9BIN','G6V','MCZ','CTP','CLEAN','UW','NINE','PT','TR','PLE','SCL','TOK','LKDIR','MIX','NOI','CAPB','ROT','SUB','INIT','ONLY','SEEDS','CS','RPT','LAM','DET','TILT','SNAP','NG','NEF','NEO','NEX','NEG','CONT','CWP','FREE','LSW','TWW','TWB','DM','EAD','E6','KW','EV','TD','LABT','GP','GM','HSF','LK','FOLDK','PB')
def tree(c,tag,name):
    p=D/tag;p.mkdir(parents=True,exist_ok=True);f=p/f'{name}.txt.gz';t=f.with_suffix('.tmp%d'%os.getpid())
    with gzip.open(t,'wt',compresslevel=4) as h:h.write((c.booster_ if hasattr(c,'booster_') else c).model_to_string())
    os.replace(t,f)
def net(state,tag,name):
    import torch;p=D/tag;p.mkdir(parents=True,exist_ok=True);torch.save(state,p/f'{name}.pt')
def settings(tag,**kw):
    p=D/tag;p.mkdir(parents=True,exist_ok=True);v={}
    for m in ('numpy','lightgbm','torch','sklearn','scipy','pandas'):
        try:v[m]=__import__(m).__version__
        except Exception:pass
    (p/f'settings_{time.strftime("%m%d_%H%M%S")}_{os.getpid()}.json').write_text(json.dumps(dict(command=sys.argv,env={k:os.environ[k] for k in KEYS if k in os.environ},versions=v,python=sys.version.split()[0],started=time.strftime('%Y-%m-%d %H:%M:%S'),**kw),indent=1),encoding='utf-8')
