"""SVG chart rendered directly from measured CSV, without extra dependencies."""
import csv,math,statistics as s
from xml.sax.saxutils import escape
from pathlib import Path
rows=list(csv.DictReader(open("homeostasis-results.csv")))
modes=['control','fixed low','adaptive'];colors=['#48617a','#d18a23','#a74683']
W,H=1350,600
out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<rect width="100%" height="100%" fill="#fafaf9"/>']
def text(x,y,t,size=15,weight='normal',fill='#232b32',anchor='start'):
 out.append(f'<text x="{x}" y="{y}" font-family="Arial,sans-serif" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(str(t))}</text>')
def line(x1,y1,x2,y2,c='#b3bcc3',w=1,dash=''):
 out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}" {("stroke-dasharray="+chr(34)+dash+chr(34)) if dash else ""}/>')
text(44,45,'BrainGPT | Does rescuing activity rescue learning?',29,'bold')
text(44,75,'Five paired seeds • controlled dorsal threshold pilot • 8 epochs on a four-symbol synthetic cycle',16,fill='#4d5b67')
# Legend
for i,(m,c) in enumerate(zip(modes,colors)):
 x=46+196*i;line(x,110,x+34,110,c,4);text(x+43,115,m,14)
line(638,110,672,110,'#59636b',2,'6 4');text(681,115,'uniform prediction',14)
text(1010,115,'Shading: ±1 SD across seeds',14,fill='#4d5b67')
panels=[
 ('eval_dorsal_silence_fraction','Dorsal silence','Fraction of evaluation steps',0,.65,[0,.1,.2,.3,.4,.5,.6],None,True),
 ('eval_accuracy','Top-1 accuracy','Fraction correct',.08,.42,[.1,.15,.2,.25,.3,.35,.4],.25,True),
 ('eval_bits_per_character','Predictive log loss','Bits per character',1.8,3.4,[2.,2.4,2.8,3.2],2.,False),
]
for j,(key,title,lab,lo,hi,ticks,base,pct) in enumerate(panels):
 x=52+j*439;y=175;w=366;h=265
 X=lambda e:x+w*e/8
 Y=lambda v:y+h*(hi-v)/(hi-lo)
 text(x,y-18,title,18,'bold');text(x,y+h+46,lab,13,fill='#4d5b67');text(x+w/2,y+h+26,'Training epoch',12,anchor='middle')
 for tick in ticks:
  if lo<=tick<=hi:
   line(x,Y(tick),x+w,Y(tick),'#dbe0e4')
   text(x-8,Y(tick)+4,f'{tick*100:.0f}%' if pct else f'{tick:.1f}',11,anchor='end')
 for e in (0,2,4,6,8):text(X(e),y+h+15,e,11,anchor='middle')
 line(x,y+h,x+w,y+h,'#7d8993');line(x,y,x,y+h,'#7d8993')
 if base is not None:line(x,Y(base),x+w,Y(base),'#59636b',1.5,'7 5')
 for mode,c in zip(modes,colors):
  means=[];dev=[]
  for e in range(9):
   vals=[float(r[key]) for r in rows if r['mode']==mode and int(r['epoch'])==e]
   means.append(s.mean(vals));dev.append(s.pstdev(vals))
  upper=[(X(e),Y(min(hi,means[e]+dev[e]))) for e in range(9)]
  lower=[(X(e),Y(max(lo,means[e]-dev[e]))) for e in reversed(range(9))]
  out.append(f'<polygon points="{" ".join(f"{a:.1f},{b:.1f}" for a,b in upper+lower)}" fill="{c}" opacity=".11"/>')
  pts=[(X(e),Y(means[e])) for e in range(9)]
  out.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a,b in pts)}" fill="none" stroke="{c}" stroke-width="2.5"/>')
  for a,b in pts:out.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3" fill="{c}"/>')
text(44,516,'Adaptive threshold cut silence in every seed (−20.39 percentage points vs control), but worsened prediction.',17,'bold')
text(44,544,'Final accuracy: control 24.06%, fixed low 24.30%, adaptive 21.41%. Final log loss: 2.371, 2.765, 2.987 bits/character.',14)
text(44,567,'Uniform: 25%/2 bits. Smoothed bigram: 100%/0.033 bits (off-scale). Same grammar at evaluation, not unseen-language generalization.',13,fill='#4d5b67')
out.append('</svg>')
Path('homeostasis-results.svg').write_text('\n'.join(out),encoding='utf-8')
