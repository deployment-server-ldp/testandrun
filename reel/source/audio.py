import numpy as np, wave
sr=48000;N=sr*16;T=np.arange(N)/sr;rng=np.random.default_rng(3)
L=np.zeros((N+sr*3,2)); wet=np.zeros_like(L)
def add(x,t,g=1,pan=0,rv=.2):
    i=int(t*sr); x=x[:len(L)-i]; s=np.stack([x*np.cos((pan+1)*np.pi/4),x*np.sin((pan+1)*np.pi/4)],1)*g*1.3; L[i:i+len(x)]+=s; wet[i:i+len(x)]+=s*rv
def tt(d): return np.arange(int(d*sr))/sr
def filt(x,lo,hi):
    X=np.fft.rfft(x);f=np.fft.rfftfreq(len(x),1/sr);return np.fft.irfft(X*(1/(1+(f/hi)**4))*(1-1/(1+(f/max(lo,1))**4)),len(x))
def boom(d=1.6): t=tt(d); return np.sin(2*np.pi*(38*t+ 70*(1-np.exp(-t*16))/16))*np.exp(-t*3)+filt(rng.normal(size=len(t)),60,1800)*np.exp(-t*14)*.5
def kick(): t=tt(.4); return np.sin(2*np.pi*(48*t+110*(1-np.exp(-t*34))/34))*np.exp(-t*9)*np.minimum(1,t*900)
def clap(): t=tt(.25); return filt(rng.normal(size=len(t)),900,6500)*(np.exp(-t*26)+.6*np.exp(-((t-.012)*300)**2))
def hat(d=.06): t=tt(d); return filt(rng.normal(size=len(t)),7000,15000)*np.exp(-t*70)
def whoosh(d,pk=.6):
    t=tt(d);n=rng.normal(size=len(t));o=np.zeros(len(t));x=t/d
    for a,b,c in [(150,600,.2),(500,1600,.45),(1400,4200,.7),(3800,9000,.9)]: o+=filt(n,a,b)*np.exp(-((x-pk*(.75+.3*c))/.2)**2)
    return o*np.sin(np.pi*x)**.7
def riser(d): t=tt(d);x=t/d;return (filt(rng.normal(size=len(t)),1500,9000)*.5+np.sin(2*np.pi*(180*t+260*t*t/d))*.18)*x**3
def pluck(f,d=.9): t=tt(d);return sum(np.sin(2*np.pi*f*h*t)*np.exp(-t*(5+3*h))/h for h in (1,2,3,4))*np.minimum(1,t*400)
def bell(f): t=tt(1.8);return (np.sin(2*np.pi*f*t)+.4*np.sin(2*np.pi*f*2.76*t)*np.exp(-t*6)+.25*np.sin(2*np.pi*f*2*t))*np.exp(-t*3.2)*np.minimum(1,t*600)
m=lambda n:440*2**((n-69)/12)
def pad(ns,d):
    t=tt(d);o=0
    for n in ns:
        for dt in (-.06,.05): 
            f=m(n+dt); o=o+sum(np.sin(2*np.pi*f*h*t+rng.random()*6)/h**1.5 for h in range(1,7))
    return o/len(ns)*np.minimum(1,t/.25)*np.minimum(1,(d-t)/.35)
def bass(n,d): t=tt(d);f=m(n);return np.tanh(1.6*(np.sin(2*np.pi*f*t)+.35*np.sin(4*np.pi*f*t)))*np.minimum(1,t*200)*np.exp(-t*2.2)*np.minimum(1,(d-t)/.03)
# Am  F  C  G ... bars of 2s
ch=[(45,[57,60,64,71]),(41,[57,60,65,69]),(48,[55,60,64,71]),(43,[55,59,62,69]),(45,[57,60,64,71]),(41,[57,60,65,69]),(48,[55,60,64,67]),(45,[57,60,64,69])]
for b,(r,c) in enumerate(ch):
    add(pad(c,2.3),b*2,.045 if b else .06,0,.5)
    if b==0: add(bass(r-12,2),0,.28); continue
    if b==7: add(bass(r-12,2),14,.3)
    else:
        for s in (0,.75,1.0,1.75): add(bass(r-12 if r>43 else r-0,.45),b*2+s,.26)
    arp=[c[0]+12,c[1]+12,c[2]+12,c[3]+12,c[2]+12,c[1]+12,c[3]+12,c[2]+12]
    if b<7:
        for i,n in enumerate(arp): add(pluck(m(n)),b*2+i*.25,.085,.5*(-1)**i,.5)
    if b<7:
        for q in range(4): add(kick(),b*2+q*.5,.62,0,.02)
        for q in (1,3): add(clap(),b*2+q*.5,.20,0,.3)
        for q in range(8): add(hat(),b*2+q*.25+.125*(q%2==9),.07 if q%2 else .035,.3,.1)
add(boom(),0,.6,0,.4);add(whoosh(.8),.55,.22);add(boom(.9),1.0,.4,0,.3)
add(riser(1.0),1.0,.3,0,.2);add(boom(2),2.0,.8,0,.4)
for t,g in((2.5,.3),(3.0,.25)): add(whoosh(.5,.5),t-.2,.25)
add(whoosh(.9),3.1,.2,.3);add(whoosh(1.2),4.4,.5,0,.3);add(boom(),5.25,.5,0,.4)
# sticks rise: centre first, then pairs
for i,n in enumerate((76,79,83,88)): add(bell(m(n)),6.08+i*.25,.13,(-.4,.4)[i%2],.7); add(whoosh(.35,.5),6+i*.25,.10)
add(whoosh(1.1),7.4,.14,.3);add(whoosh(1.1),8.75,.35);add(whoosh(1.2),11.4,.5,0,.3);add(boom(2.2),12.25,.7,0,.5)
for i,n in enumerate((69,76,81,84)): add(bell(m(n)),13.3+i*.07,.10,0,.9)
add(boom(2),14,.5,0,.5)
# reverb
ir=rng.normal(size=(int(2.2*sr),2))*np.exp(-np.arange(int(2.2*sr))/sr*3.2)[:,None]
n=len(wet)+len(ir)
rv=np.stack([filt(np.fft.irfft(np.fft.rfft(wet[:,k],n)*np.fft.rfft(ir[:,k],n),n)[:N],200,6500) for k in(0,1)],1)
x=L[:N]+rv*.022
x=np.tanh(x*1.15/ max(1e-9,np.percentile(abs(x),99.9))*.9)
x*=np.minimum(1,(16-T)/.9)[:,None]; x*=.89/abs(x).max()
w=wave.open('music.wav','wb');w.setnchannels(2);w.setsampwidth(2);w.setframerate(sr);w.writeframes((x*32767).astype('<i2').tobytes())
