import sys, json, re, hashlib, pandas as pd
from PIL import Image, ImageDraw
D='georgia_part_d/data/'  # run from the repo root
OUT=sys.argv[1]
c=pd.read_csv(D+'predictions/cnn_predictions.csv').set_index('building_id')
COL=[(255,255,255),(255,212,0),(255,140,0),(255,42,42)]
def polys(scene):
    doc=json.loads(open(D+f'test_scenes/{scene}_pre_disaster.json').read()); out={}
    for f in doc['features']['xy']:
        if f.get('properties',{}).get('feature_type') not in (None,'building'): continue
        bid=hashlib.sha256(f"{scene}:{f['properties']['uid']}".encode()).hexdigest()[:24]
        n=[float(v) for v in re.findall(r'-?\d+\.?\d*', f['wkt'].split('((')[1].split(')')[0])]
        out[bid]=list(zip(n[0::2],n[1::2]))
    return out
panels=[]
for scene,box in [('hurricane-harvey_00000117',(150,200,790,840)),('hurricane-matthew_00000107',(0,384,640,1024))]:
    post=Image.open(D+f'test_scenes/{scene}_post_disaster.png').convert('RGB'); P=polys(scene)
    for col in ['label','pred_label']:
        im=post.copy(); dr=ImageDraw.Draw(im)
        for bid,pts in P.items():
            if bid in c.index: dr.polygon(pts,outline=COL[int(c.loc[bid,col])],width=3)
        panels.append(im.crop(box))
S=640; G=16
W=Image.new('RGB',(4*S+3*G+G,S),(255,255,255))
for i,p in enumerate(panels): W.paste(p,(i*(S+G)+(G if i>=2 else 0),0))
W.save(OUT); print(W.size)
