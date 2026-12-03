"""Reproduce the Part 4b evidence through Streamlit's REAL upload widgets."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path

import sqlite3
import sys
from importlib.metadata import version

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bird_cbir.demo import strict_json
from bird_cbir.real_runtime import artifact_hashes

GROUPS = {"hsv":128, "lbp":59, "hu":7, "glcm":6}
PROFILE = "FUSION4_GLCM_V2"
QUERY = "Query_Birds/query_0013_Brewer_Blackbird.jpg"

def digest(data):
    return sha256(data).hexdigest()

def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")

def render(out, rows):
    sheet = Image.new("RGB", (1500, 808), "#f0f4f6")
    draw = ImageDraw.Draw(sheet)
    def label(x, y, value, size, bold=False):
        name = "segoeuib.ttf" if bold else "segoeui.ttf"
        fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        font = ImageFont.truetype(str(fonts / name), size)
        draw.text((x, y), value, font=font, fill="#142c40")
    label(30, 18, "Bird_CBIR · Query 0013 và Top 5", 31, True)
    label(30, 56, PROFILE + " · REAL", 20)
    cards = [("Ảnh truy vấn · 0013", "Brewer Blackbird", "", "query.jpg")]
    cards += [(f"Hạng {r['rank']} · ID {r['image_id']}", r["species"], f"Điểm {r['total']:.12f}", r["file"]) for r in rows]
    for j, (title, species, score, file) in enumerate(cards):
        x, y = 30 + (j%3)*490, 88 + (j//3)*360
        draw.rounded_rectangle((x, y, x+458, y+344), 15, fill="white")
        with Image.open(out/"images"/file) as src:
            picture = ImageOps.contain(src.convert("RGB"), (425, 240))
        sheet.paste(picture, (x+(458-picture.width)//2, y+43))
        label(x+16,y+9,title,24,True)
        label(x+16,y+290,species,22)
        label(x+16,y+317,score,19)
    sheet.save(out/"top5.png")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out=parser.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    media=ROOT/"data/media"
    raw=(media/QUERY).read_bytes()
    query_sha=digest(raw)
    with (media/"gallery_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        gallery=list(csv.DictReader(f))
    with (media/"query_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        query_row=next(row for row in csv.DictReader(f) if row["image_path"]==QUERY)
    assert query_row["processed_sha256"]==query_sha
    assert len(gallery)==1000
    # Check bytes and CUB source identity, before using the ranking.
    for row in gallery:
        gallery_sha=digest((media/row["image_path"]).read_bytes())
        assert gallery_sha==row["processed_sha256"] and gallery_sha!=query_sha
        assert row["original_image_id"]!=query_row["original_image_id"]
    config=ROOT/"config/real.json"
    os.environ["BIRD_CBIR_REAL_CONFIG"]=str(config)
    def hashes():
        return {**artifact_hashes(candidate=ROOT/"extractor", sqlite=ROOT/"data/bird_database.db",
            gallery_manifest=media/"gallery_manifest.csv", extraction_manifest=ROOT/"data/extraction_manifest.json",
            profiles=ROOT/"config/profiles.real.proposed.json"), "receipt":digest((ROOT/"config/approval.json").read_bytes()),
            "real_config":digest(config.read_bytes())}
    before=hashes()
    ui=AppTest.from_file(str(ROOT/"src/bird_cbir/app.py"), default_timeout=40).run()
    ui.radio[0].set_value("REAL").run()
    ui.selectbox[1].select(PROFILE).run()
    def upload(name, data, mime):
        ui.file_uploader[0].set_value((name,data,mime)).run()
        ui.button[0].click().run()
        assert not ui.exception, ui.exception
        return ui.session_state["search_run"][1]
    result=upload(Path(QUERY).name,raw,"image/jpeg")
    assert result.mode=="REAL" and result.status=="COMPLETE"
    assert result.requested_profile==result.effective_profile==PROFILE
    assert tuple(result.active_groups)==tuple(GROUPS)
    assert len(result.hits)==5 and not ui.error
    assert result.trace.query.content_sha256==query_sha
    assert result.snapshot_id=="sqlite-"+before["sqlite"]
    expected_headings=[f"**#{h.rank} · {h.image_id}**" for h in result.hits]
    displayed=[x.value for x in ui.markdown if x.value.startswith("**#")]
    assert displayed==expected_headings and not any("Ảnh không khả dụng" in w.value for w in ui.warning)
    image_widgets = ui.get("imgs") or ui.get("image")
    assert len(image_widgets)>=6, [(node.type) for node in ui if "im" in node.type]
    spec=json.loads((ROOT/"extractor/FeatureSpec.json").read_text(encoding="utf-8"))
    assert spec["feature_version"]==result.feature_version
    from extractor import extract_image
    extracted=extract_image(raw)
    assert extracted.ok
    vectors={}
    for (group,dim),array in zip(GROUPS.items(),extracted.vectors,strict=True):
        assert array.shape==(dim,) and array.dtype==np.float32 and np.isfinite(array).all()
        assert spec["groups"][group]["dimension"]==dim
        assert array.tolist()==list(result.trace.query.groups[group].values)
        vectors[group]=array
    (out/"images").mkdir()
    (out/"images/query.jpg").write_bytes(raw)
    rows=[]
    by_id={r["image_id"]:r for r in gallery}
    with sqlite3.connect((ROOT/"data/bird_database.db").as_uri()+"?mode=ro&immutable=1",uri=True) as conn:
        for hit, candidate in zip(result.hits,result.trace.candidates,strict=True):
            ref=candidate["reference"]
            assert hit.image_id==ref.image_id and hit.score==candidate["score"]
            manifest=by_id[hit.image_id]
            assert manifest["image_path"]==hit.image_uri
            for (g,dim),(table,col) in zip(GROUPS.items(), [("feature_hsv","histogram_blob"),("feature_lbp","histogram_blob"),("feature_hu_moments","vector_blob"),("feature_glcm","vector_blob")],strict=True):
                blob,=conn.execute(f"SELECT {col} FROM {table} WHERE image_id=?",(hit.image_id,)).fetchone()
                assert len(blob)==dim*4 and np.frombuffer(blob,dtype="<f4").tolist()==list(ref.groups[g].values)
            this_file=f"{hit.rank}-{hit.image_id}.jpg"
            image=(media/hit.image_uri).read_bytes()
            assert digest(image)==ref.content_sha256==manifest["processed_sha256"]
            (out/"images"/this_file).write_bytes(image)
            terms=candidate["group_terms"]
            assert all(terms[g]["normalized_weight"]==.25 for g in GROUPS)
            summed=math.fsum(terms[g]["score"]*.25 for g in GROUPS)
            assert math.isclose(summed,hit.score,abs_tol=1e-15,rel_tol=0)
            rows.append(dict(rank=hit.rank,image_id=hit.image_id,species=manifest["species_name"] or ref.species_label,
                             **{g:terms[g]["score"] for g in GROUPS},total=hit.score,file=this_file))
    assert rows==sorted(rows,key=lambda row:(-row["total"],row["image_id"]))
    with (out/"top5.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    np.savez_compressed(out/"query-vectors.float32.npz",**vectors)
    with np.load(out/"query-vectors.float32.npz",allow_pickle=False) as restored:
        for g in GROUPS:
            assert restored[g].dtype==np.float32 and np.array_equal(restored[g],vectors[g])
    save_json(out/"query-vectors.json",dict(dtype="float32",feature_version=result.feature_version,
        groups={group:array.tolist() for group,array in vectors.items()}))
    (out/"search-result.json").write_bytes(strict_json(result))
    (out/"query-trace.json").write_bytes(strict_json(result.trace))
    render(out,rows)
    malformed=upload("invalid.jpg",b"invalid JPEG payload","image/jpeg")
    tiny=BytesIO()
    Image.new("RGB",(2,2)).save(tiny,format="PNG")
    degenerate=upload("tiny.png",tiny.getvalue(),"image/png")
    for response in (malformed,degenerate):
        assert response.mode=="REAL" and not hasattr(response,"hits")
    assert malformed.code=="INVALID_IMAGE"
    assert degenerate.code=="INVALID_IMAGE" and degenerate.details["reason"]=="IMAGE_TOO_SMALL"
    assert not [x for x in ui.markdown if x.value.startswith("**#")]
    assert before==hashes()
    save_json(out/"verification.json",dict(entry="Streamlit AppTest · upload and Top 5 button",streamlit=version("streamlit"),
        query_path="data/media/"+QUERY,query_sha256=query_sha,query_source_id=query_row["original_image_id"],
        gallery_hashes_checked=len(gallery),same_content=0,same_cub_source_id=0,displayed_headings=displayed,
        ids=[r["image_id"] for r in rows],dtype="float32",dimensions=GROUPS,extractor_metadata=dict(extracted.metadata),
        artifact_hashes_before_and_after=before,invalid=json.loads(strict_json(malformed)),
        degenerate=json.loads(strict_json(degenerate))))
    print("REAL Top 5:", [r["image_id"] for r in rows], "| invalid:", malformed.code, "| tiny:",degenerate.code)
    print(out)
if __name__=="__main__":
    main()




