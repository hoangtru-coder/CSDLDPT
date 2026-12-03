"""Validate the sealed REAL batch and export evidence for Part 4c."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
from statistics import mean
import csv, json, math, sys
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bird_cbir.evaluation import metrics_at_k
from bird_cbir.real_runtime import artifact_hashes

def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def hashof(p): return sha256(p.read_bytes()).hexdigest()
def dump(p,v): p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def write(p,rs):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)

def main(batch, out):
    r=ROOT
    batch=Path(batch)
    out=Path(out)
    media=r/'data/media'
    hand=r/'data/evaluation'
    approval=r/'config/approval.json'
    m=load(batch/'experiment-manifest.json')
    current=artifact_hashes(candidate=r/'extractor',sqlite=r/'data/bird_database.db',
      gallery_manifest=media/'gallery_manifest.csv',extraction_manifest=r/'data/extraction_manifest.json',
      profiles=r/'config/profiles.real.proposed.json')
    assert current==m['sha256']==load(approval)['sha256']
    for path,h in m['implementation_sha256'].items(): assert hashof(r/path)==h,path
    assert hashof(hand/'queries.json')==m['queries_sha256']
    assert hashof(media/'query_manifest.csv')==m['query_manifest_sha256']
    assert hashof(approval)==m['approval_sha256']
    assert hashof(hand/'relevance.json')==m['judgments_sha256']==hashof(batch/'relevance.locked.json')
    assert hashof(hand/'split-audit.json')==load(approval)['evaluation']['split_sha256']==hashof(batch/'split-audit.json')
    assert hashof(batch/'profiles.json')==current['profiles']
    split=load(batch/'split-audit.json')
    assert not split['candidates'] and not split['exact']
    signature={k:m[k] for k in ('sha256','implementation_sha256','queries_sha256','query_manifest_sha256','approval_sha256')}
    assert load(r/'evidence/smoke/smoke-pass.json')==dict(status='PASS',case_count=4,**signature)
    check4b=load(r/'evidence/part4b-demo/verification.json')
    assert all(check4b['artifact_hashes_before_and_after'][k]==v for k,v in current.items())
    profiles=m['profiles']
    assert profiles==['B0_V2','FUSION4_GLCM_V2'] and m['status']=='COMPLETE' and m['scope']=='batch'
    gallery={x['image_id']:x for x in rows(media/'gallery_manifest.csv')}
    queries={x['id']:x for x in load(hand/'queries.json')['queries']}
    qmeta={x['image_path']:x for x in rows(media/'query_manifest.csv')}
    assert len(gallery)==1000 and len(queries)==len(qmeta)==75
    assert Counter(x['cohort'] for x in queries.values())=={'same_species_proxy':66,'visual_outside_species':9}
    assert {x['original_image_id'] for x in gallery.values()}.isdisjoint(x['original_image_id'] for x in qmeta.values())
    assert {x['duplicate_group_id'] for x in gallery.values() if x['duplicate_group_id']}.isdisjoint(x['duplicate_group_id'] for x in qmeta.values() if x['duplicate_group_id'])
    for g in gallery.values(): assert hashof(media/g['image_path'])==g['processed_sha256']
    for q in queries.values():
        assert hashof(media/q['file'])==q['sha256']==qmeta[q['file']]['processed_sha256']
    assert {g['processed_sha256'] for g in gallery.values()}.isdisjoint(q['sha256'] for q in queries.values())
    judgments=load(batch/'relevance.locked.json')['judgments']
    allrows=rows(batch/'per-query.csv')
    indexed={(x['query_id'],x['requested_profile']):x for x in allrows}
    assert len(indexed)==len(allrows)==m['rows']==150
    groups={p:[] for p in profiles}
    outside=[]
    detail={}
    for qid,q in queries.items():
        species=qmeta[q['file']]['species_id']
        related={k:int(g['species_id']==species) for k,g in gallery.items()}
        is_out=q['cohort']=='visual_outside_species'
        judgment=judgments[qid]
        assert judgment['complete']==(not is_out)
        assert (judgment['labels'] is None and not sum(related.values())) if is_out else judgment['labels']==related
        for p in profiles:
            x=indexed[qid,p]
            t=load(batch/'trace'/p/(qid+'.json'))
            result=t['response']
            ids=json.loads(x['ranked_ids'])
            assert x['mode']==x['dataset']==result['mode']=='REAL'
            assert t['query_sha256']==q['sha256'] and result['snapshot_id']==m['snapshot_id']
            assert t['query_id']==qid and x['cohort']==t['cohort']==q['cohort'] and x['search_query_id']==result['query_id']
            assert x['effective_profile']==result['effective_profile']==p and result['status']=='COMPLETE'
            assert x['failed']==x['short']=='False' and x['coverage_mode']=='REQUESTED'
            assert len(ids)==5 and ids==[h['image_id'] for h in result['hits']]
            assert int(x['eligible'])==1000
            met=metrics_at_k(ids,gallery,judgment['labels'],complete=judgment['complete'])
            for field in ('precision','recall','f1','ap','relevant_total'):
                val=getattr(met,field)
                assert (not x[field]) if val is None else math.isclose(float(x[field]),val,abs_tol=1e-14)
            if not is_out: groups[p].append(met)
            for h in result['hits']:
                g=gallery[h['image_id']]
                assert h['image_uri']==g['image_path']
                if is_out:
                    img=batch/'images'/p/qid/f"{h['rank']}-{h['image_id']}.jpg"
                    assert hashof(img)==g['processed_sha256']
                    outside.append(dict(query_id=qid,query_species=qmeta[q['file']]['species_name'],profile=p,rank=h['rank'],image_id=h['image_id'],species=g['species_name'],score=h['score'],precision='N/A',recall='N/A',f1='N/A',ap='N/A',image=g['image_path']))
            detail[qid,p]=dict(result=result,ids=ids,hits=sum(related[i] for i in ids),R=sum(related.values()))
    agg=rows(batch/'aggregate.csv')
    metrics=[]
    for p in profiles:
        vals=groups[p]
        a=next(x for x in agg if x['requested_profile']==p and x['cohort']=='same_species_proxy' and x['coverage_mode']=='ALL')
        result=dict(profile=p, planned=66,valid=len(vals))
        for label,field in [('precision','precision'),('recall','recall'),('f1','f1'),('map','ap')]:
            value=mean(getattr(x,field) for x in vals)
            assert int(a[label+'_n'])==len(vals) and math.isclose(float(a[label]),value,abs_tol=1e-14)
            result[label]=value
        result.update(json.loads(a['success_latency']))
        metrics.append(result)
    assert json.loads((r/'evidence/part4b-demo/verification.json').read_text())['ids']==detail['13',profiles[1]]['ids']
    pairs=[(detail[q,profiles[0]],detail[q,profiles[1]]) for q in queries if detail[q,profiles[0]]['R']]
    differences=dict(hsv_more=sum(x['hits']>y['hits'] for x,y in pairs),fusion_more=sum(x['hits']<y['hits'] for x,y in pairs),equal=sum(x['hits']==y['hits'] for x,y in pairs),different_top1=sum(x['ids'][0]!=y['ids'][0] for x,y in pairs),disjoint_top5=sum(not set(x['ids'])&set(y['ids']) for x,y in pairs),positive=[sum(z[k]['hits']>0 for z in pairs) for k in (0,1)])
    best=max((k for k in detail if detail[k]['R']),key=lambda k:detail[k]['hits'])
    out.mkdir(parents=True,exist_ok=True)
    write(out/'metrics.csv',metrics)
    write(out/'outside-top5.csv',outside)
    dump(out/'verification.json',dict(batch=str(batch),images_hashed=1075,rechecked_rows=150,smoke_cases=4,metrics=metrics,paired=differences,best=best,artifact_hashes=current,source_signature=signature))
    def sheet(name, cases):
        im=Image.new('RGB',(1320,190*len(cases)), '#f1f5f9')
        d=ImageDraw.Draw(im)
        font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',19)
        for j,(qid,p) in enumerate(cases):
            q=queries[qid]
            assert hashof(media/q['file'])==q['sha256']
            y=j*190
            d.text((15,y+4),f"Query {int(qid):02d} | {qmeta[q['file']]['species_name']} | {p}",font=font,fill='#152c45')
            for i,(path,label) in enumerate([(q['file'],'Query')]+[(gallery[id]['image_path'],f"#{k} · ID {id}") for k,id in enumerate(detail[qid,p]['ids'],1)]):
                x=15+218*i
                with Image.open(media/path) as picture:
                    picture.thumbnail((205,129))
                    im.paste(picture,(x,y+30))
                d.text((x,y+161),label,font=font,fill='#152c45')
        im.save(out/name)
    ids=[q for q,x in queries.items() if x['cohort']=='visual_outside_species']
    for j in range(0,len(ids),3): sheet(f'outside-{j+1:02d}-{j+3:02d}.jpg',[(q,p) for q in ids[j:j+3] for p in profiles])
    sheet('cases.jpg',[(q,p) for q in dict.fromkeys([best[0],'13','1']) for p in profiles])
    for q in dict.fromkeys([best[0],'13','1']):
      for p in profiles:
        z=detail[q,p]
        print(q,p,z['hits'],z['R'],[(id,gallery[id]['species_name']) for id in z['ids']])
        print([{g:round(v['score'],5) for g,v in c['group_terms'].items()} for c in z['result']['trace']['candidates'][:2]])
    print(differences)

if __name__=='__main__':
    main(*sys.argv[1:])

