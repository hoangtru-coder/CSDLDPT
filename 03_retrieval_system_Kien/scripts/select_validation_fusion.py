"""Select Fusion weights on CUB query images disjoint from gallery and test."""
from pathlib import Path
import argparse,csv,hashlib,io,itertools,json,sys
from collections import Counter
import cv2,numpy as np
from PIL import Image
R=Path(__file__).resolve().parents[1]; W=R.parent; M=R/'data/media'; I=W/'Bird_CBIR_integration'
sys.path[:0]=[str(R/'src'),str(I)]
from integration.src.feature_adapter import extract_query_features
from integration.src.database_adapter import get_gallery_feature_matrices
from bird_cbir.similarity import GLCM_BOUNDS,GLCM_WEIGHTS
from bird_cbir.evaluation import metrics_at_k
from audit_split import fingerprint
from fusion_batch_scoring import prepare_gallery,score_groups,GROUPS
ap=argparse.ArgumentParser();ap.add_argument('source',type=Path);ap.add_argument('out',type=Path);args=ap.parse_args()
def sha(b):return hashlib.sha256(b).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def table(p):
 return dict(line.split(maxsplit=1) for line in p.read_text().splitlines() if line.strip())
def hashes(raw):
 img=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
 h,w=img.shape; crop=img[h//10:h-h//10,w//10:w-w//10]
 return [fingerprint(a) for frame in (img,crop) for a in (frame,frame[:,::-1])]
def transform(raw,box):
 from PIL import ImageOps
 import math
 with Image.open(io.BytesIO(raw)) as src:
  im=src.convert('RGB')
  x,y,w,h=map(float,box.split()); m=.12*max(w,h)
  view=im.crop((max(0,math.floor(x-m)),max(0,math.floor(y-m)),min(im.width,math.ceil(x+w+m)),min(im.height,math.ceil(y+h+m))))
  view=ImageOps.contain(view,(320,240),Image.Resampling.LANCZOS)
  out=Image.new('RGB',(320,240));out.paste(view,((320-view.width)//2,(240-view.height)//2))
  f=io.BytesIO();out.save(f,format='JPEG',quality=95,subsampling=0)
  return f.getvalue()
src=args.source; out=args.out; out.mkdir(parents=True,exist_ok=False); (out/'images').mkdir()
names=table(src/'images.txt'); classes=table(src/'image_class_labels.txt'); boxes=table(src/'bounding_boxes.txt')
gallery=rows(M/'gallery_manifest.csv'); test=rows(M/'query_manifest.csv')
locked=load(R/'data/evaluation/queries.json')['queries']
assert len(gallery)==1000 and len(test)==len(locked)==75
assert {x['file']:x['sha256'] for x in locked}=={x['image_path']:x['processed_sha256'] for x in test}
manifest_hashes={name:sha((M/name).read_bytes()) for name in ('gallery_manifest.csv','query_manifest.csv')}
old=load(R/'evidence/batch/experiment-manifest.json')
assert old['query_manifest_sha256']==manifest_hashes['query_manifest.csv']
assert old['sha256']['gallery_manifest']==manifest_hashes['gallery_manifest.csv']
assert old['queries_sha256']==sha((R/'data/evaluation/queries.json').read_bytes())
used_ids={x['original_image_id'] for x in gallery+test}
used_hash={x[k] for x in gallery+test for k in ('original_sha256','processed_sha256')}
pool=[]; original_count=0
for x in gallery+test:
 b=(M/x['image_path']).read_bytes();assert sha(b)==x['processed_sha256'];pool.extend(hashes(b))
 original=src/'images'/x['original_rel_path']
 if original.is_file():
  b=original.read_bytes();assert sha(b)==x['original_sha256'],original
  pool.extend(hashes(b));original_count+=1
reject=Counter(); selected=[]; seen=set()
eligible_species={x['species_id'] for x in gallery}
ordered=sorted(names,key=lambda i:sha(('Bird_CBIR-validation-v1:'+i).encode()))
review=[]
for i in ordered:
 path=src/'images'/names[i]
 if not path.is_file() or classes[i] not in eligible_species or classes[i] in seen:continue
 if i in used_ids:reject['same_cub_id']+=1;continue
 raw=path.read_bytes(); prepared=transform(raw,boxes[i]); rawhash=sha(raw); ph=sha(prepared)
 if rawhash in used_hash or ph in used_hash: reject['same_sha256']+=1;continue
 var=hashes(raw)+hashes(prepared)
 nearest=min((v^p).bit_count() for v in var for p in pool)
 if nearest<=6:
  reject['phash_le_6']+=1;review.append(dict(id=i,reason='phash_le_6',distance=nearest));continue
 name=i+'.jpg';(out/'images'/name).write_bytes(prepared)
 selected.append(dict(id=i,species_id=classes[i],source_path=names[i],original_sha256=rawhash,prepared_sha256=ph,nearest_phash=nearest,file=name))
 seen.add(classes[i]);used_hash.update((rawhash,ph));pool.extend(var)
assert len(selected)>=30
dump(out/'validation_manifest.json',selected)
dump(out/'split_audit.json',dict(selected=len(selected),rejected=dict(reject),near_duplicate_exclusions=review,processed_reference_count=1075,verified_original_reference_count=original_count,method='ID and SHA-256, plus DCT pHash full/center crop and horizontal flip on all available originals and processed files, reject <= 6',manifest_hashes=manifest_hashes,order='SHA-256 Bird_CBIR-validation-v1:CUB_ID, max one per gallery species',source_annotations={k:sha((src/k).read_bytes()) for k in ('images.txt','image_class_labels.txt','bounding_boxes.txt')},preprocessing='CUB bbox margin 12% of max side; fit 320x240 black padding; no mirror; JPEG 95 4:4:4'))
g=get_gallery_feature_matrices(); ids=list(map(str,g['image_ids'])); a=prepare_gallery(g)
species={r['image_id']:r['species_id'] for r in gallery}
assert len(ids)==1000 and set(ids)==set(species)
lock=load(I/'integration/UPSTREAM_LOCK.json')
for name,hash_ in lock['sha256'].items():assert sha((I/'integration'/name.replace(chr(92),'/')).read_bytes())==hash_
grid=[tuple(x/10 for x in w) for w in itertools.product(range(1,8),repeat=4) if sum(w)==10]+[(.25,)*4]
rankings=[]; aggregate=np.zeros((len(grid),2))
for x in selected:
 raw=(out/'images'/x['file']).read_bytes()
 v=extract_query_features(cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR))
 component=score_groups(a,v)
 label={i:int(species[i]==x['species_id']) for i in ids}
 ranked=np.lexsort((np.broadcast_to(ids,(len(grid),len(ids))),-(component@np.array(grid).T).T),axis=1)[:,:5]
 for k,idx in enumerate(ranked):
  m=metrics_at_k([ids[z] for z in idx],ids,label,complete=True)
  aggregate[k]+=(m.ap,m.precision)
ranking=sorted(range(len(grid)),key=lambda k:(-aggregate[k,0],-aggregate[k,1],sum((x-.25)**2 for x in grid[k]),grid[k]))
with (out/'weight_search.csv').open('w',encoding='utf8',newline='') as f:
 writer=csv.writer(f);writer.writerow([*GROUPS,'mAP@5','P@5'])
 for k in ranking:writer.writerow([*grid[k],*(aggregate[k]/len(selected))])
winner=ranking[0]
dump(out/'weight_lock.json',dict(weights=dict(zip(GROUPS,grid[winner])),validation_queries=len(selected),candidates=len(grid),selection='maximum validation mAP@5, then P@5, distance to equal weights, lexicographic',mAP_at_5=aggregate[winner,0]/len(selected),P_at_5=aggregate[winner,1]/len(selected),validation_manifest_sha256=sha((out/'validation_manifest.json').read_bytes()),split_sha256=sha((out/'split_audit.json').read_bytes()),weight_search_sha256=sha((out/'weight_search.csv').read_bytes()),upstream_lock_sha256=sha((I/'integration/UPSTREAM_LOCK.json').read_bytes()),test_queries_sha256=sha((R/'data/evaluation/queries.json').read_bytes())))
print(len(selected),grid[winner],aggregate[winner]/len(selected),original_count)

