from pathlib import Path
import sys,csv,json,hashlib,itertools,time,platform,subprocess,importlib.metadata,argparse
import cv2,numpy as np
from statistics import mean,median
from math import ceil
R=Path(__file__).resolve().parents[1]; W=R.parent; I=W/'Bird_CBIR_integration'; H=I/'integration'; E=R/'data/evaluation'; M=R/'data/media'
sys.path[:0]=[str(R/'src'),str(I)]
from integration.src.feature_adapter import extract_query_features
from integration.src.database_adapter import get_gallery_feature_matrices
from bird_cbir.evaluation import metrics_at_k
from fusion_batch_scoring import prepare_gallery,score_groups
parser=argparse.ArgumentParser()
parser.add_argument('--weight-lock',type=Path)
parser.add_argument('--out',type=Path)
args=parser.parse_args()
if bool(args.weight_lock)!=bool(args.out):
 parser.error('--weight-lock and --out must be provided together')
def j(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,r):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
def dump(p,x): p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
lock=j(H/'UPSTREAM_LOCK.json')
for name,h in lock['sha256'].items(): assert sha(H/name.replace('\\','/'))==h,name
for n,x in lock['upstream'].items():
 p=I/'audit/upstream'/n
 def git(*args): return subprocess.check_output(['git','-C',str(p),*args],text=True).strip()
 assert git('rev-parse','HEAD')==x['sha'] and not git('status','--porcelain','--untracked-files=no')
approve=j(R/'config/approval.json')
assert sha(E/'relevance.json')==approve['evaluation']['judgments_sha256']
assert sha(E/'split-audit.json')==approve['evaluation']['split_sha256']
assert sha(M/'gallery_manifest.csv')==sha(H/'data/gallery_manifest.csv')
split=j(E/'split-audit.json'); assert not split['exact'] and not split['candidates']
gm={x['image_id']:x for x in read(M/'gallery_manifest.csv')}
qm={x['image_path']:x for x in read(M/'query_manifest.csv')}
qs=j(E/'queries.json')['queries']; labels=j(E/'relevance.json')['judgments']
assert len(qs)==len(qm)==75 and len(gm)==1000
for k in ('original_image_id','processed_sha256','duplicate_group_id'):
 assert {x[k] for x in gm.values() if x[k]}.isdisjoint(x[k] for x in qm.values() if x[k])
for x in [*gm.values(),*qm.values()]: assert sha(M/x['image_path'])==x['processed_sha256']
g=get_gallery_feature_matrices(); ids=list(map(str,g['image_ids']))
assert set(ids)==set(gm)
groups=['hsv','lbp','hu_moments','glcm']
for i,m in zip(ids,g['metadata'],strict=True):
 assert m['image_path']==gm[i]['image_path'] and m['file_name']==gm[i]['file_name'] and m['species_name']==gm[i]['species_name']
for group,n in zip(groups,(128,59,7,6),strict=True):
 assert g[group].shape==(1000,n) and g[group].dtype==np.float32 and np.isfinite(g[group]).all()
a=prepare_gallery(g)
profiles={}
for n in range(1,5):
 for combo in itertools.combinations(groups,n):
  key=('B0_A01A08' if combo==('hsv',) else 'FUSION4_A01A08' if n==4 else '+'.join(combo).upper())
  profiles[key]=np.array([1/n if k in combo else 0 for k in groups])
for key,w in {'HSV_DOMINANT':(.7,.1,.1,.1),'COLOR_TEXTURE':(.5,.25,0,.25),'COLOR_SHAPE':(.7,0,.3,0)}.items():profiles[key]=np.array(w)
weight_evidence=None
if args.weight_lock:
 weight_evidence=j(args.weight_lock)
 assert weight_evidence['test_queries_sha256']==sha(E/'queries.json')
 assert weight_evidence['upstream_lock_sha256']==sha(H/'UPSTREAM_LOCK.json')
 for name,key in [('validation_manifest.json','validation_manifest_sha256'),('split_audit.json','split_sha256'),('weight_search.csv','weight_search_sha256')]:
  assert sha(args.weight_lock.parent/name)==weight_evidence[key]
 weights=np.array([weight_evidence['weights'][k] for k in groups])
 assert np.all(weights>0) and np.isclose(weights.sum(),1,rtol=0,atol=1e-12)
 profiles={k:profiles[k] for k in ['B0_A01A08','FUSION4_A01A08']}
 profiles['FUSION_VALIDATED_A01A08']=weights
out=args.out or W/'results/REAL_FINAL'
out.mkdir(parents=True,exist_ok=args.out is None);(out/'query_traces').mkdir(exist_ok=True)
def extract(q):
 raw=(M/q['file']).read_bytes()
 assert hashlib.sha256(raw).hexdigest()==q['sha256']
 vec=extract_query_features(cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR))
 for k,n in zip(groups,(128,59,7,6),strict=True): assert vec[k].shape==(n,) and vec[k].dtype==np.float32 and np.isfinite(vec[k]).all()
 return vec
for q in qs[:30]: extract(q)
res=[];tops=[]
for q in qs:
 start=time.perf_counter(); v=extract(q); t=time.perf_counter()
 scores=score_groups(a,v)
 t2=time.perf_counter()
 truth=labels[q['id']]
 same={i:int(gm[i]['species_id']==qm[q['file']]['species_id']) for i in ids}
 assert (truth['labels']==same and sum(same.values())>0) if truth['complete'] else truth['labels'] is None and not sum(same.values())
 trace=dict(query=q,groups=groups,vectors={k:v[k].tolist() for k in groups},rankings={})
 for p,w in profiles.items():
  r0=time.perf_counter(); total=scores@w; selected=np.lexsort((ids,-total))[:5]; r1=time.perf_counter()
  chosen=[ids[i] for i in selected]
  metrics=metrics_at_k(chosen,ids,truth['labels'],complete=truth['complete'])
  ranks=[k for k,i in enumerate(chosen,1) if same[i]]
  res.append(dict(query=q['id'],file=q['file'],profile=p,cohort=q['cohort'],precision=metrics.precision,recall=metrics.recall,f1=metrics.f1,ap=metrics.ap,hr=int(bool(ranks)) if truth['complete'] else None,mrr=1/ranks[0] if ranks else 0 if truth['complete'] else None,extraction_ms=(t-start)*1000,similarity_ms=(t2-t)*1000,ranking_ms=(r1-r0)*1000,total_ms=(t2-start+r1-r0)*1000))
  hits=[dict(query=q['id'],profile=p,rank=k,image_id=ids[i],species=gm[ids[i]]['species_name'],file=gm[ids[i]]['image_path'],relevant=same[ids[i]] if truth['complete'] else None,score=float(total[i]),**dict(zip(groups,map(float,scores[i])))) for k,i in enumerate(selected,1)]
  tops+=hits;trace['rankings'][p]=hits
 dump(out/'query_traces'/f"{q['id']}.json",trace)
summary=[]
for p in profiles:
 a0=[x for x in res if x['profile']==p and x['precision'] is not None]
 assert len(a0)==66
 row=dict(profile=p,valid=len(a0),executed=sum(x['profile']==p for x in res))
 for k in ('precision','recall','f1','ap','hr','mrr'):row[k]=mean(x[k] for x in a0)
 for k in ('extraction_ms','similarity_ms','ranking_ms','total_ms'):
  xs=sorted(x[k] for x in a0);row[k+'_median']=median(xs);row[k+'_p95']=xs[ceil(.95*len(xs))-1]
 summary.append(row)
write(out/'per_query_results.csv',res);write(out/'top5_results.csv',tops);write(out/'profile_summary.csv',summary)
if args.weight_lock:
 dump(out/'validation_weight_lock.json',weight_evidence)
else:
 write(out.parent/'FINAL_METRICS.csv',summary)
dump(out/'experiment.json',dict(lock=lock,profiles={p:v.tolist() for p,v in profiles.items()},queries=75,gallery=1000,species=len({x['species_id'] for x in gm.values()}),preflight_queries=30,python=platform.python_version(),platform=platform.platform(),opencv=cv2.__version__,numpy=np.__version__,streamlit=importlib.metadata.version('streamlit'),timing='shared extraction and four-group scoring per query followed by weighted scoring/ranking per profile'))
print(len(res),len(tops))


