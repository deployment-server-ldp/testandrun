import numpy as np
from PIL import Image, ImageDraw, ImageFilter
D='/tmp/claude-0/-home-user-testandrun/c44c6d12-43da-52ea-af58-ec3057bc2b8a/images/'
im=Image.open(D+'2.webp').convert('RGBA'); W,H=im.size
# ---- side logo repair: re-project the crisp front logo on the side panel
def coeffs(dst,src):
    A=[];b=[]
    for (x,y),(u,v) in zip(dst,src):
        A+= [[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]]; b+=[u,v]
    return np.linalg.solve(np.array(A,float),np.array(b,float))
rgb=np.array(im.convert('RGB')).astype(float)
front=[(250,1036),(572,1060),(572,1292),(250,1262)]
side=[(756,1034),(756,830),(828,800),(828,1002)]
lum=np.clip((rgb[...,1]-70)/110,0,1); lm=Image.fromarray((lum*255).astype('uint8'))
big=4
m=lm.transform((W*big//1,H*big),Image.PERSPECTIVE,coeffs([(x*big,y*big) for x,y in side],front),Image.BICUBIC)
gate=Image.new('L',(W*big,H*big),0);ImageDraw.Draw(gate).polygon([(x*big,y*big) for x,y in side],fill=255)
m=np.minimum(np.array(m),np.array(gate)); m=np.array(Image.fromarray(m).resize((W,H),Image.LANCZOS))/255.
reg=Image.new('L',(W,H),0);ImageDraw.Draw(reg).polygon([(750,815),(832,790),(832,1030),(750,1045)],fill=255)
reg=np.array(reg.filter(ImageFilter.GaussianBlur(1.5)))/255.
# clean maroon: per-row interpolation from panel strips above/below the logo
y0,y1=805,1055
fill=rgb.copy()
for x in range(745,836):
    a=np.median(rgb[775:795,x],0) if x<800 else np.median(rgb[745:775,x],0); b=np.median(rgb[1060:1085,x],0)
    t=np.linspace(0,1,y1-y0+40)[:,None]; fill[y0-20:y1+20,x]=a*(1-t)+b*t
fill+=np.random.default_rng(1).normal(0,1.2,(H,W,1))
rgb=rgb*(1-reg[...,None])+fill*reg[...,None]
rgb=rgb*(1-m[...,None])+np.array([222,222,232.])*m[...,None]
arr=np.dstack([np.clip(rgb,0,255),np.array(im)[...,3]]).astype('uint8')
im=Image.fromarray(arr)
# ---- 2x master
S=2
def up(i): 
    r=i.convert('RGB').resize((W*S,H*S),Image.LANCZOS).filter(ImageFilter.UnsharpMask(1.6,70,2))
    r.putalpha(i.getchannel('A').resize((W*S,H*S),Image.LANCZOS)); return r
M=up(im)
def poly(p):
    k=2; g=Image.new('L',(W*S*k//2*1,H*S*k//2*1),0) 
    g=Image.new('L',(W*4,H*4),0); ImageDraw.Draw(g).polygon([(x*4,y*4) for x,y in p],fill=255)
    return np.array(g.resize((W*S,H*S),Image.BOX)).astype(float)/255
def smooth(pts,n=12):
    out=[];P=[pts[0]]+pts+[pts[-1]]
    for i in range(1,len(P)-2):
        p0,p1,p2,p3=map(np.array,P[i-1:i+3])
        for t in np.linspace(0,1,n,endpoint=False):
            out.append(tuple(.5*(2*p1+(p2-p0)*t+(2*p0-5*p1+4*p2-p3)*t*t+(3*p1-p0-3*p2+p3)*t**3)))
    return out+[pts[-1]]
c=lambda x,y:(130+x/2,230+y/2)
rim=smooth([c(20,655),c(60,657),c(98,672),c(122,705),c(136,770),c(152,860),c(170,938),c(195,1000),c(232,1044),c(290,1058),c(420,1064),c(640,1075),c(850,1082),c(905,1064),c(942,1010),c(960,930),c(974,850),c(992,750),c(1014,698),c(1055,676),c(1120,674),c(1190,674),c(1247,655)])
F=poly(rim+[c(1247,590),(900,525),(1024,640),(1024,1536),(0,1536),(0,rim[0][1])])
A=np.array(M).astype(float)
def save(mask,n,base=A):
    o=base.copy(); o[...,3]*=mask; Image.fromarray(o.astype('uint8')).save(n)
def ln(a,b,y): return a[0]+(b[0]-a[0])*(y-a[1])/(b[1]-a[1])
def edge(a,b): return lambda y: ln(a,b,y)
e12=edge(c(185,55),c(212,1050)); e23=edge(c(349,50),c(363,1060)); e34=edge(c(533,0),c(541,1070))
e45=edge(c(707,0),c(708,1080)); e56=edge(c(864,36),c(863,1080)); e67=edge(c(1040,303),c(1037,676))
r6=edge(c(1062,36),c(1062,303)); r7=edge(c(1246.5,303),c(1246.5,655))
B=800
def stick(l,r,top,rtop=None,ytop=None):
    # rtop: wider right edge above ytop (where the next stick has not started)
    p=[(l(top),top)]
    if rtop: p+=[(rtop(top),top),(rtop(ytop),ytop),(r(ytop),ytop)]
    else: p+=[(r(top),top)]
    p+=[(r(B),B),(l(B),B)]
    (ax,ay),(bx,by)=p[0],p[1]; q=3.2
    p=[(ax+.6,ay+q),(ax+1.4,ay+1.1),(ax+q,ay+.2),(bx-q,by+.2),(bx-1.4,by+1.1),(bx-.6,by+q)]+p[2:]
    return poly(p)
k=lambda v:(lambda y:v)
st=[stick(k(100),e12,395.5),
 stick(e12,e23,256),
 stick(e23,e34,128.8),
 stick(e34,e45,9,k(494.5),124.5),
 stick(e45,e56,125,k(580),247),
 stick(e56,e67,246.5,r6,380.5),
 stick(e67,r7,380.5)]
NF=1-F
union=np.zeros_like(F)
# complete the strip of sticks 4-6 that the next stick hides in the photo
AX={}
for i,l,r,rt,yt,top in [(3,e34,e45,494.5,124.5,9),(4,e45,e56,580,247,125),(5,e56,e67,660.5,380.5,246.5)]:
    o=A.copy(); ref=o[int((top+25)*S):int((yt-15)*S)].mean(0)
    for y in range(int((yt-3)*S),B*S):
        x0=int(r(y/S)*S)-5; x1=int(rt*S)+4
        o[y,x0:x1,:3]=np.clip(np.percentile(o[y,x0-75:x0-12,:3],70,axis=0)*(ref[x0:x1,:3]/ref[x0-75:x0-12,:3].mean(0)),0,255); o[y,x0:x1,3]=255
    AX[i]=(o,stick(l,k(rt),top))
for i,s in enumerate(st):
    save(s*NF,f's{i+1}.png') if False else None
    o,s2=AX.get(i,(A,s)); o=o.copy(); o[...,3]*=s2
    # let paper continue beneath the rim so nothing peeks through
    o[...,3]*=(NF>.02)
    Image.fromarray(o.astype('uint8')).save(f's{i+1}.png'); union=np.maximum(union,s)
save(F,'front.png')
# back = lid, extended to the left behind the sticks
from PIL import ImageFilter as IF
dil=np.array(Image.fromarray((union*255).astype('uint8')).filter(IF.MaxFilter(9))).astype(float)/255
back=A.copy(); back[...,3]*=np.clip(1-dil-F,0,1)*(np.arange(W*S)[None,:]>655*S)
X=np.arange(W*S)[None,:]/S; Yy=np.arange(H*S)[:,None]/S
back[...,3]*=np.where(Yy<377,np.clip((X-663)/26,0,1),np.where(Yy<540,np.clip((X-756)/16,0,1),1))
rng=np.random.default_rng(2)
def mir(x,a,b):
    w=b-a; t=(x-a)%(2*w); return a+np.where(t<w,t,2*w-1-t)
xs=np.arange(232*S,int(790*S))
ext=np.zeros_like(A)
yy=np.arange(H*S)
t1=(yy<379*S)
src1=mir(xs,666*S,752*S); src2=mir(xs,757*S,812*S)
w=np.clip((np.arange(600*S)/S-354)/22,0,1)[:,None,None]
ext[:600*S,xs]=A[:600*S][:,src1]*(1-w)+A[:600*S][:,src2]*w
ext[300*S:600*S,xs,3]=255
ext[:376*S,715*S:,3]=0
# remove vertical repetition: blur horizontally
pil=Image.fromarray(ext[...,:3].astype('uint8'))
e=ext[...,:3]; cs=np.cumsum(np.pad(e[:,xs],((0,0),(41,40),(0,0)),mode='edge'),1); e[:,xs]=(cs[:,81:]-cs[:,:-81])/81 if cs.shape[1]-81==len(xs) else np.pad((cs[:,81:]-cs[:,:-81])/81,((0,0),(0,len(xs)-(cs.shape[1]-81)),(0,0)),mode='edge')
e+=rng.normal(0,1.5,e.shape[:2]+(1,))
sh=np.clip((np.arange(W*S)-232*S)/(430*S),0,1)**.6*.45+.55
e*=sh[None,:,None]
al=ext[...,3]; al[600*S:]=0; al[560*S:]=0
al[:]*= (np.arange(W*S)[None,:]>=232*S)
# rounded upper-left corner
cut=poly([(232,300),(238,284),(252,274),(266,268),(1000,268),(1000,600),(232,600)]); al*=cut
ext=np.clip(ext,0,255)
ba=back[...,3:]/255; ea=ext[...,3:]/255
oa=ba+ea*(1-ba); oc=(back[...,:3]*ba+ext[...,:3]*ea*(1-ba))/np.maximum(oa,1e-4)
Image.fromarray(np.dstack([oc,oa*255]).clip(0,255).astype('uint8')).save('back.png')
# ---- floor reflection (per-column mirror about each face's base line)
a=np.array(im).astype(float); R=np.zeros((420,W,4))
for x in range(W):
    col=np.where(a[1300:,x,3]>128)[0]
    if len(col)==0 or x<143: continue
    yb=1300+col[-1]
    n=min(420,yb); 
    off=yb-1420
    for_y=yb-np.arange(n)
    ys=np.arange(n)+off; ok=(ys>=0)&(ys<420)
    R[ys[ok],x]=a[for_y[ok],x]; R[ys[ok],x,3]*=np.clip(1-np.arange(n)[ok]/300,0,1)**1.6
R=Image.fromarray(R.astype('uint8')); pm=R.filter(ImageFilter.GaussianBlur(3)); pm.save('refl.png')  # placed at y=1420
# preview
def comp(d):
    o=Image.new('RGBA',(W*S,H*S),(225,225,232,255)); o.alpha_composite(Image.open('back.png'))
    for i,dy in enumerate(d):
        s=Image.open(f's{i+1}.png'); q=Image.new('RGBA',s.size); q.paste(s,(0,int(dy*S))); o.alpha_composite(q)
    o.alpha_composite(Image.open('front.png')); return o
tops=[397,257,130,10,125,247,381]
o=Image.new('RGB',(2300,1000))
for i,d in enumerate([[0]*7,[max(0,(500-t))*.55 for t in tops],[500-t for t in tops]]):
    o.paste(comp(d).convert('RGB').crop((220,0,1980,1640)).resize((766,714)),(i*767,0))
o.save('p.png'); comp([500-t for t in tops]).convert('RGB').crop((260,460,1700,1200)).save('r.png'); comp([0]*7).convert('RGB').crop((1400,1500,1700,2100)).resize((600,1200)).save('q.png')
mr=Image.open(D+'1.webp').convert('RGB').crop((0,790,560,1030)); 
m=np.array(mr).astype(float); h,w=m.shape[:2]; d=np.clip((246-m.mean(2))/150,0,1)
yy,xx=np.mgrid[:h,:w]; f=np.clip(xx/90,0,1)*np.clip((w-xx)/110,0,1)*np.clip(yy/30,0,1)*np.clip((h-12-yy)/45,0,1)
g=np.clip(1-np.maximum(0,(xx-470)/40)*np.maximum(0,(yy-150)/40),0,1)
o=np.zeros((h,w,4)); o[...,:3]=(120,96,104); o[...,3]=np.clip(d*2.0,0,1)*f*g*255
Image.fromarray(o.astype('uint8')).resize((w*2,h*2),Image.LANCZOS).save('maz.png')
