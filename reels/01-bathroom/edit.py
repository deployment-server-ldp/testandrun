"""Reel 01 edit. usage: edit.py src.mp4 layers_dir music.wav out.mp4 [preview-times,comma,separated]"""
import sys,subprocess,numpy as np,cv2
from scipy.interpolate import PchipInterpolator as P
src,L,mus,out=sys.argv[1:5]; prev=[float(x) for x in sys.argv[5].split(',')] if len(sys.argv)>5 else None
W,H,FPS,DUR=1080,1920,30,19.2
c=cv2.VideoCapture(src); F=[]
while True:
    ok,f=c.read()
    if not ok: break
    F.append(f)
sf=c.get(5); h,w=F[0].shape[:2]; print(len(F),sf)
# start, end, [(progress, source second)...], (zoom,cx,cy) from -> to
SH=[(0,2.4,[(0,1.45),(1,2.12)],(1.02,.45,.45),(1.16,.40,.43)),
    (2.4,4.8,[(0,2.2),(.38,3.75),(1,4.9)],(1.0,.5,.5),(1.08,.5,.45)),
    (4.8,6.0,[(0,4.45),(1,5.0)],(1.42,.66,.36),(1.55,.66,.33)),
    (6.0,7.2,[(0,4.9),(1,5.4)],(1.55,.33,.5),(1.42,.35,.5)),
    (7.2,9.6,[(0,5.5),(.42,7.15),(1,7.85)],(1.08,.5,.45),(1.04,.48,.46)),
    (9.6,10.8,[(0,7.5),(1,7.95)],(1.4,.42,.56),(1.54,.42,.56)),
    (10.8,12.0,[(0,8.95),(1,9.4)],(1.5,.55,.42),(1.42,.55,.54)),
    (12.0,14.7,[(0,8.15),(.4,9.2),(1,9.75)],(1.0,.5,.5),(1.07,.5,.52))]
dis=cv2.DISOpticalFlow_create(2); fc={}
gx,gy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
def flow(i):
    if i not in fc:
        a,b=[cv2.cvtColor(F[k],6) for k in(i,i+1)]
        fc[i]=[cv2.GaussianBlur(x,(0,0),3) for x in(dis.calc(a,b,None),dis.calc(b,a,None))]
        for k in[k for k in fc if abs(k-i)>8]: del fc[k]
    return fc[i]
def at(s):
    x=np.clip(s*sf,0,len(F)-1.001); i=int(x); u=np.float32(x-i)
    if u<.04: return F[i].astype(np.float32)
    if u>.96: return F[i+1].astype(np.float32)
    f,b=flow(i)
    A=cv2.remap(F[i],gx-u*f[...,0],gy-u*f[...,1],1,borderMode=1).astype(np.float32)
    B=cv2.remap(F[i+1],gx-(1-u)*b[...,0],gy-(1-u)*b[...,1],1,borderMode=1).astype(np.float32)
    return A*(1-u)+B*u
sm=lambda x:(lambda x:x*x*(3-2*x))(np.clip(x,0,1)); eo=lambda x:1-(1-np.clip(x,0,1))**4
MAP=[P(*zip(*s[2])) for s in SH]
def shot(k,t):
    a,b,_,z0,z1=SH[k]; p=(t-a)/(b-a); m=MAP[k]
    v=abs(m(min(p+.01,1))-m(max(p-.01,0)))/(.02*(b-a)); n=11 if v>1.15 else 1
    im=sum(at(float(m(np.clip(p+(j/n-.4)*.6/FPS/(b-a)*(n>1),0,1)))) for j in range(n))/n
    e=sm(p); z,cx,cy=[q+(r-q)*e for q,r in zip(z0,z1)]
    z*=1+.05*np.exp(-(t-a)*11)*(k>0)                       # small settle on every cut
    s=max(W/w,H/h)*z; hw,hh=W/2/s/w,H/2/s/h; cx=np.clip(cx,hw,1-hw); cy=np.clip(cy,hh,1-hh)
    im=cv2.warpAffine(im,np.float32([[s,0,W/2-cx*w*s],[0,s,H/2-cy*h*s]]),(W,H),flags=cv2.INTER_LANCZOS4,borderMode=1)
    im=im+.55*(im-cv2.GaussianBlur(im,(0,0),2.2))
    x=np.clip(im/255,0,1); x=x+.10*(x-.5)*4*x*(1-x)          # light contrast only, hues untouched
    return x
rd=lambda n:(lambda i:(i[...,:3].astype(np.float32)/255,i[...,3:].astype(np.float32)/255))(cv2.imread(f'{L}/{n}.png',-1))
TX=[('a',.0,2.2),('b',2.9,4.65),('c',7.8,9.5),('d',12.4,14.3)]
TI={k+n:rd(f't_{k}{n}') for k,_,_ in TX for n in'12'}
yy=np.linspace(0,1,H,dtype=np.float32)[:,None,None]; grad=np.exp(-((yy-.685)/.15)**2)*.5
def text(x,t):
    for k,a,b in TX:
        if not a<=t<b: continue
        g=min(sm((t-a)/.35) if a else 1,sm((b-t)/.3)); x=x*(1-grad*g)
        for n,d in(('1',0),('2',.14)):
            q=eo((t-a+(.25 if a==0 else 0)-d)/.65); o=sm((t-a+(.25 if a==0 else 0)-d)/.35)*sm((b-t)/.3)
            c_,al=TI[k+n]; hh=c_.shape[0]; y=(1238 if n=='1' else 1238+(118 if k=='a' else 98)); off=int(round((1-q)*70))
            al=al[:hh-off]*o; c_=c_[:hh-off]; r=slice(y+off,y+hh); x[r]=x[r]*(1-al)+c_*al
    return x
bg=cv2.imread(f'{L}/e_bg.png').astype(np.float32)/255; EN=[rd(f'e_{i}') for i in range(6)]
def end(t):
    x=bg.copy()
    for i,(c_,al) in enumerate(EN):
        d=[.1,.75,1.0,1.2,1.35,1.55][i]; o=sm((t-d)/.55); q=eo((t-d)/.9)
        if o<=0: continue
        s=.92+.08*q if i==0 else 1; M=np.float32([[s,0,540*(1-s)],[0,s,630*(1-s)+(0 if i==0 else (1-q)*28)]])
        if q<.999: al=cv2.warpAffine(al,M,(W,H))[...,None]; c_=cv2.warpAffine(c_,M,(W,H),borderMode=1)
        x=x*(1-al*o)+c_*al*o
    return x
def frame(t):
    if t<14.75:
        k=max(i for i,s in enumerate(SH) if t>=s[0]-1e-6); x=shot(k,min(t,14.69))
        x=text(x,t)
        if t<.4: x=x*(.55+.45*sm(t/.4))
    if t>=14.4:
        u=sm((t-14.4)/.35); e=end(t-14.4); x=e if u>=1 else x*(1-u)+e*u
    return (np.clip(x,0,1)*255+.5).astype(np.uint8)
if prev:
    g=[cv2.resize(frame(t),(360,640),interpolation=3) for t in prev]
    while len(g)%6: g.append(g[-1]*0)
    cv2.imwrite(out,np.vstack([np.hstack(g[i:i+6]) for i in range(0,len(g),6)])); sys.exit()
ff=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-i',mus,
 '-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-af','loudnorm=I=-14:TP=-1.5:LRA=11','-ar','48000',
 '-c:v','libx264','-preset','slow','-crf','16','-maxrate','20M','-bufsize','30M','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
 '-c:a','aac','-b:a','256k','-t',str(DUR),'-movflags','+faststart',out],stdin=subprocess.PIPE)
# frames are rendered in order-preserving chunks, one worker per core; the settled closing screen is reused
import multiprocessing as mp
cv2.setNumThreads(1); job=lambda i: frame(i/FPS).tobytes()
def work(i): return job(i)
hold=int((14.4+2.6)*FPS)
with mp.get_context('fork').Pool(max(1,mp.cpu_count()-1)) as pool:
    for b in pool.imap(work,range(hold+1),chunksize=10): ff.stdin.write(b)
for _ in range(hold+1,int(DUR*FPS)): ff.stdin.write(b)
ff.stdin.close(); sys.exit(ff.wait())
