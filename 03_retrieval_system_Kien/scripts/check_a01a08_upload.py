from streamlit.testing.v1 import AppTest
from pathlib import Path
from PIL import Image
from io import BytesIO
from bird_cbir.demo import strict_json
import json
p=Path('data/media/Query_Birds/query_0013_Brewer_Blackbird.jpg')
ui=AppTest.from_file(str(Path('src/bird_cbir/app.py').resolve()),default_timeout=50).run()
ui.radio[0].set_value('REAL').run()
ui.selectbox[1].select('FUSION4_A01A08').run()
out=Path('../audit/FINAL_REVISION')
def test(name,data,mime):
 ui.file_uploader[0].set_value((name,data,mime)).run()
 ui.button[0].click().run()
 assert not ui.exception,ui.exception
 return ui.session_state['search_run'][1]
r=test(p.name,p.read_bytes(),'image/jpeg')
assert hasattr(r,'hits'),r
t=json.loads(Path('../results/REAL_FINAL/query_traces/13.json').read_text(encoding='utf8'))
assert r.snapshot_id.startswith('sqlite-33346c12')
assert [h.image_id for h in r.hits]==[x['image_id'] for x in t['rankings']['FUSION4_A01A08']]
assert all(abs(h.score-x['score'])<1e-12 for h,x in zip(r.hits,t['rankings']['FUSION4_A01A08']))
assert [m.value for m in ui.markdown if m.value.startswith('**#')]==[f'**#{h.rank} · {h.image_id}**' for h in r.hits]
(out/'streamlit-real-result.json').write_bytes(strict_json(r))
png=BytesIO()
with Image.open(p) as image:image.save(png,format='PNG')
assert len(test('query.png',png.getvalue(),'image/png').hits)==5
bad=test('bad.jpg',b'no image','image/jpeg')
tiny=BytesIO();Image.new('RGB',(2,2)).save(tiny,format='PNG')
small=test('small.png',tiny.getvalue(),'image/png')
assert bad.details['reason']=='DECODE_FAILED' and small.details['reason']=='IMAGE_TOO_SMALL'
(out/'streamlit-upload-check.json').write_text(json.dumps(dict(jpeg='PASS',png='PASS',bad=bad.details['reason'],small=small.details['reason'],ids=[h.image_id for h in r.hits],snapshot=r.snapshot_id),indent=2))
print('PASS', [h.image_id for h in r.hits])

