# Regenerates figures/fig_data.pdf. Needs slide_pack/ (from /scratch/<netid>/slide_pack.tar.gz); set SP below.
import csv, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image, ImageDraw
from shapely import wkt
SP='slide_pack/'; OUT='report/figures/'
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif'],'pdf.fonttype':42,
                     'font.size':8,'axes.edgecolor':'#666666','axes.linewidth':0.6})
TXT='#191919'; TXT2='#666666'
DMG=[('No damage','#257de0'),('Minor','#00b894'),('Major','#f2a600'),('Destroyed','#ec4647')]
KEY={'no-damage':0,'minor-damage':1,'major-damage':2,'destroyed':3}
def hex2rgb(h): return tuple(int(h[i:i+2],16) for i in (1,3,5))

# ---------- Figure 1: scene with outlines + one crop pair per damage level
s='santa-rosa-wildfire_00000147'
rows=list(csv.DictReader(open(SP+f'scene/{s}_buildings.csv')))
scene={}
for w in ('pre','post'):
    im=Image.open(SP+f'scene/{s}_{w}.png').convert('RGB'); d=ImageDraw.Draw(im)
    for r in rows:
        if r['damage'] not in KEY: continue
        pts=list(wkt.loads(r['outline_wkt']).exterior.coords)
        d.line(pts,fill=(255,255,255),width=8,joint='curve')
        d.line(pts,fill=hex2rgb(DMG[KEY[r['damage']]][1]),width=4,joint='curve')
    scene[w]=im
picks=['no-damage_2_wildfire_45f9caad57e15b9c6c06c5a1','minor-damage_2_tornado_a9057d4c9836b276dea8203e',
       'major-damage_1_tornado_77f1a29a0359b5d9ed8b9afe','destroyed_2_wildfire_7b7b02304783ecddb3634c4e']
W,H=5.5,1.98
fig=plt.figure(figsize=(W,H))
side=1.35; top=0.36; x0=0.02
def ax_at(x,y,w,h): return fig.add_axes([x/W,(H-y-h)/H,w/W,h/H])
for j,(w,t) in enumerate([('pre','Before'),('post','After')]):
    ax=ax_at(x0+j*(side+0.04),top,side,side); ax.imshow(scene[w]); ax.set_axis_off(); ax.set_title(t,fontsize=8,color=TXT,pad=2)
c=0.6; gx=x0+2*(side+0.04)+0.12; gap=0.04
for i,p in enumerate(picks):
    name,col=DMG[i]
    for k,w in enumerate(('pre','post')):
        ax=ax_at(gx+i*(c+gap),top+k*(c+0.1)+0.04,c,c); ax.imshow(Image.open(SP+f'examples/{p}_{w}.png')); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_edgecolor(col); sp.set_linewidth(2.2)
        if k==0: ax.set_title(name,fontsize=7.5,color=TXT,pad=4)
        if i==0: ax.set_ylabel('Before' if w=='pre' else 'After',fontsize=7,color=TXT2,labelpad=2)
fig.text((x0+side+0.02)/W,0.03,'(a) One scene pair, buildings outlined by damage',ha='center',fontsize=7.5,color=TXT)
fig.text((gx+2*(c+gap)-gap/2)/W,0.03,'(b) One crop pair per damage level',ha='center',fontsize=7.5,color=TXT)
fig.legend(handles=[Patch(facecolor=cc,edgecolor='none',label=n) for n,cc in DMG],loc='upper center',
           bbox_to_anchor=(0.5,1.0),ncol=4,frameon=False,fontsize=7.5,handlelength=1,columnspacing=1.2)
fig.savefig(OUT+'fig_data.pdf',dpi=300); fig.savefig(OUT+'fig_data.png',dpi=200); plt.close(fig)

print('ok')
