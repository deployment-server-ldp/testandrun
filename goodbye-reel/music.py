"""Original soft piano + pad score, synthesised from scratch (no samples)."""
import numpy as np, wave, sys
SR=48000;D=47.6;n=int(SR*D);rng=np.random.default_rng(5)
dry=np.zeros((n+SR*6,2));wet=np.zeros_like(dry)
hz=lambda m:440*2**((m-69)/12)
def put(x,t,pan=0,g=1,send=.5):
    i=max(0,int(t*SR))
    if i>=len(dry):return
    x=x[:len(dry)-i]*g;l,r=np.cos((pan+1)*np.pi/4),np.sin((pan+1)*np.pi/4)
    st=np.stack([x*l,x*r],1);dry[i:i+len(x)]+=st;wet[i:i+len(x)]+=st*send
def piano(m,t,v=.5,L=4.5,pan=None):
    f=hz(m);k=np.arange(int(L*SR))/SR;x=0
    for h in range(1,9):
        fh=f*h*(1+.0004*h*h)**.5
        if fh>9000:break
        a=v**(.4*h)/h**1.25
        for d in(-.35,.35):x=x+a*np.sin(2*np.pi*(fh+d*.5)*k+h)*np.exp(-k*(.55+.35*h+f/900))
    x*=np.minimum(k/.006,1)*np.minimum((L-k)/.3,1)
    th=np.convolve(rng.normal(0,1,2400),np.ones(60)/60,'same')*np.exp(-np.arange(2400)/500)
    x[:2400]+=th*.12*v
    put(x,t+rng.normal(0,.006),(m-64)/40 if pan is None else pan,.2*v,.6)
def pad(ms,t,L,v):
    k=np.arange(int((L+2)*SR))/SR;e=np.clip(k/1.6,0,1)**1.5*np.clip((L+2-k)/2.2,0,1)
    for m in ms:
        for p in(-.6,.6):
            f=hz(m)*(1+p*.0025);x=sum(np.sin(2*np.pi*f*h*k+rng.uniform(0,6))/h**2.1 for h in range(1,6))
            put(x*e*(1+.12*np.sin(2*np.pi*.23*k+p)),t,p,.03*v,.7)
def bell(m,t,v,pan):
    k=np.arange(int(2.5*SR))/SR;f=hz(m)
    put((np.sin(2*np.pi*f*k)*np.exp(-k*2.6)+.3*np.sin(2*np.pi*f*2.76*k)*np.exp(-k*7))*np.minimum(k/.003,1),t,pan,.05*v,1)
def air(t,L,lo,hi,v,peak=.5,pan=0):
    N=int(L*SR);X=np.fft.rfft(rng.normal(0,1,N));f=np.fft.rfftfreq(N,1/SR);X*=np.exp(-((np.log(f+1)-np.log((lo*hi)**.5))/np.log(hi/lo)*2)**2)
    x=np.fft.irfft(X,N);x/=np.abs(x).max();u=np.arange(N)/N;e=np.where(u<peak,(u/peak)**2,((1-u)/(1-peak))**2);put(x*e,t,pan,v,.5)
# bar 3.4 s; D major, sunrise lands on bar 10 (34.0 s)
Dm,Bm,G,A=([38,57,62,66],[35,54,62,66],[31,55,59,66],[33,57,61,64])
bars=[Dm,Bm,G,A,Bm,G,Dm,A,G,A,Dm,G,G,Dm]
mel=[[(0,78),(1,76),(2,74)],[(1,73),(2,74)],[(0,71),(2,69)],[(0,73),(2,76)],[(0,78),(1.5,76),(3,74)],[(0,71),(2,74)],
[(0,78),(1,81),(2,78)],[(0,76),(2,73)],[(0,74),(1,76),(2,78)],[(0,76),(2,73),(3,76)],
[(0,81),(1,78),(2,81),(3,83)],[(0,83),(1.5,81),(3,78)],[(0,78),(1,76),(2,74),(3,76)],[(0,74)]]
B=.85
for i,(c,ml) in enumerate(zip(bars,mel)):
    t=i*4*B;big=1 if 10<=i<13 else(.35 if i<2 else .6 if i not in(5,) else .45)
    pad([x+(12 if x<50 else 0) for x in c],t,3.4,.55+.9*big*(i>0))
    piano(c[0]+(12 if c[0]<35 else 0),t,.45+.25*big,5)
    if big==1:piano(c[0]+12,t,.5,5)
    if i==13:
        for j,m in enumerate([50,57,62,66,69]):piano(m,t+j*.12,.42,5)
    else:
        a=c[1:]+[c[2]];st=[1,2,3,4,5,6,7] if big>=.6 else[2,4,6]
        for s in st:piano([a[0],a[1],a[2],a[1]][s%4]+(12 if big==1 and s%2 else 0),t+s*B/2,.27+.15*big)
    for b,m in ml:piano(m,t+b*B,.5+.22*big)
# picture sync
air(2.6,2.6,150,900,.10,.6)                      # camera steps back
k=np.arange(int(.5*SR))/SR;put(np.sin(2*np.pi*(520*k-300*k*k))*np.exp(-k*11)*np.minimum(k/.004,1),9.95,.3,.05,.4) # phone off
NP=16
for i in range(NP):
    on=13.6+(i*.618%1)*1.1+(.2 if i else 0);off=18.5+(i*.37%1)*1.1 if i else 19.75
    p=np.sin(i*2.4)*.7;air(on,.5,300,1600,.03 if i else .08,.25,p);air(off,.45,700,5000,.028 if i else .08,.12,p)
for i in range(8):bell([74,78,81,83,86,83,86,90][i],21.5+i*.21,.7,-.6+i*.17)
bell(93,27.5,.5,.6);bell(90,27.75,.4,0);bell(86,28.0,.35,-.5)
air(31.6,3.6,250,2500,.10,.68)                   # rise into dawn
for i,m in enumerate([86,90,93]):bell(m,45.2+i*.15,.8,.3)
L=int(3.6*SR);tt=np.arange(L)/SR;out=dry.copy()
for ch in(0,1):
    ir=rng.normal(0,1,L)*np.exp(-tt*2.0)*np.minimum(tt/.02,1);X=np.convolve(ir,np.hanning(15)/7,'same');X/=np.sqrt((X**2).sum())
    N=len(dry)+L;out[:,ch]+=.55*np.fft.irfft(np.fft.rfft(wet[:,ch],N)*np.fft.rfft(X,N),N)[:len(dry)]
o=out[:n];o[-int(1.4*SR):]*=(np.linspace(1,0,int(1.4*SR))**1.5)[:,None]
o=np.tanh(o/np.abs(o).max()*1.25)*.85
w=wave.open(sys.argv[1],'wb');w.setnchannels(2);w.setsampwidth(2);w.setframerate(SR);w.writeframes((o*32767).astype('<i2').tobytes());w.close()
