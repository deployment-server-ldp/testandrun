"""Original luxury-style instrumental + sound design. 100 BPM, 8 bars = 19.2 s. usage: music.py out.wav [variant 1|2]"""
import sys, numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
from scipy.io import wavfile
SR=48000; B=.6; BAR=2.4; T=19.2; N=int(T*SR); rng=np.random.default_rng(7)
f=lambda m:440*2**((m-69)/12)
def filt(x,c,k,o=2): return sosfilt(butter(o,c,k,fs=SR,output='sos'),x,axis=0)
def put(bus,t,x,g=1,pan=0):
    i=int(t*SR); 
    if i<0: x=x[-i:]; i=0
    x=x[:max(0,N-i)]; a=(pan+1)*np.pi/4
    bus[i:i+len(x),0]+=x*g*np.cos(a)*1.414; bus[i:i+len(x),1]+=x*g*np.sin(a)*1.414
tt=lambda d:np.arange(int(d*SR))/SR
pad,pl,dr,bs,fx=[np.zeros((N,2)) for _ in range(5)]
ch=[[57,64,67,71,72],[53,60,64,67,72],[48,55,64,67,71],[55,62,66,69,71]]   # Am9 Fmaj9 Cmaj7 Gmaj9
V=int(sys.argv[2]) if len(sys.argv)>2 else 1
prog=[0,1,2,3,0,1,2,2]; root=[33,29,36,31]
if V==2:   # warmer: Dbmaj9 Bbm9 Gbmaj9 Ab6/9
    ch=[[56,60,63,65,68],[53,56,60,61,65],[53,56,58,61,65],[55,58,60,63,65]]; root=[37,34,30,32]; prog=[0,1,2,3,0,1,2,0]
for b,c in enumerate(prog):
    d=BAR+1.2; t=tt(d); env=np.clip(t/.5,0,1)*np.clip((d-t)/1.2,0,1)
    for j,m in enumerate(ch[c]):
        for det,p in((-.06,-.7),(.05,.7),(0,0)):
            x=sum(np.sin(2*np.pi*f(m+det)*k*t+rng.random()*6)/k**1.9 for k in range(1,7)); put(pad,b*BAR,x*env,.05,p)
    if b<6:
        for k,s in enumerate([0,.75*2,2.5]):
            t=tt(.9 if k else 1.3); x=np.tanh(1.5*np.sin(2*np.pi*f(root[c])*t)+.35*np.sin(4*np.pi*f(root[c])*t))*np.exp(-t*2.6)*np.clip(t/.008,0,1)
            if b>0: put(bs,b*BAR+s*B,x,.34)
    pat=[0,2,4,3,1,4,2,3] if V==1 else [4,2,3,1,4,0,3,2]
    for k in range(8):
        if b==7 and k>0: break
        m=ch[c][pat[k]]+12; t=tt(1.4)
        x=(np.sin(2*np.pi*f(m)*t+1.6*np.exp(-t*9)*np.sin(2*np.pi*f(m)*2*t)))*np.exp(-t*4.2)*np.clip(t/.003,0,1)
        put(pl,b*BAR+k*B/2,x,.13*(1 if k%2==0 else .62),.45*(-1)**k)
def kick():
    t=tt(.4); return np.sin(2*np.pi*(46*t+(95/38)*(1-np.exp(-38*t))))*np.exp(-t*9)
def clap():
    t=tt(.3); return filt(rng.normal(size=len(t)),[1100,6500],'band')*(np.exp(-t*22)+.5*np.exp(-np.maximum(t-.012,0)*30))
def hat(o=0):
    t=tt(.2); return filt(rng.normal(size=len(t)),8000,'high')*np.exp(-t*(16 if o else 65))
duck=np.ones(N)
for b in range(1,6):
    for q in range(4):
        t0=b*BAR+q*B; put(dr,t0,kick(),.62)
        i=int(t0*SR); d=1-.42*np.exp(-tt(.5)*8); duck[i:i+len(d)]*=d[:N-i]
        if q%2 and b>1: put(dr,t0,clap(),.13)
        put(dr,t0+B/2,hat(q==3),.07,.25)
        if b>1: put(dr,t0+B/4,hat(),.028,-.3); put(dr,t0+3*B/4,hat(),.035,-.3)
def whoosh(d,peak,lo,hi):
    t=tt(d); n=rng.normal(size=len(t)); u=t/d; w=np.where(u<peak,(u/peak)**2.4,((1-u)/(1-peak))**2)
    o=np.zeros(len(t)); cs=np.geomspace(lo,hi,6)
    for i,c in enumerate(cs): o+=filt(n,[c*.75,c*1.35],'band')*np.exp(-((np.minimum(u/peak,1)*5-i)/1.1)**2)
    return o*w
def boom(d=2.2):
    t=tt(d); return np.sin(2*np.pi*(38*t+(50/9)*(1-np.exp(-9*t))))*np.exp(-t*2.6)*np.clip(t/.004,0,1)
for t0,d,g,p in[(2.4,.9,.5,-.3),(7.2,.9,.5,.3),(12,.8,.42,-.3),(14.4,1.3,.55,0)]: put(fx,t0-d*.6,whoosh(d,.6,350,5000),g,p)
for t0 in(4.8,6,9.6,10.8): put(fx,t0-.2,whoosh(.36,.55,900,6000),.2,.2)
for t0,g in((0,.5),(2.4,.45),(7.2,.35),(14.4,.7)): put(fx,t0,boom(),g)
for k,m in enumerate([76,79,83,88] if V==1 else [77,80,84,89]):   # logo reveal chime
    t=tt(2.6); put(fx,14.55+k*.09,sum(np.sin(2*np.pi*f(m)*h*t)*np.exp(-t*(1.7+h))/h**1.5 for h in(1,2.01,3.02)),.085,(-1)**k*.4)
pad=filt(pad,2600,'low')*duck[:,None]; bs*=duck[:,None]
t=tt(2.6); ir=np.stack([filt(rng.normal(size=len(t)),[250,6500],'band') for _ in'LR'],1)*np.exp(-t*2.5)[:,None]; ir/=np.sqrt((ir**2).sum(0))
send=pad*.35+pl*.7+fx*.35+dr*.05
wet=np.stack([fftconvolve(send[:,i],ir[:,i])[:N] for i in(0,1)],1)
mix=filt(pad+pl+dr+bs+fx+wet*.6,28,'high')
x=np.arange(N)/SR; mix*=np.clip((T-x)/1.6,0,1)[:,None]**1.3
mix=np.tanh(mix/np.percentile(np.abs(mix),99.9)*.7)*.9
wavfile.write(sys.argv[1],SR,(mix*32767).astype('int16'))
