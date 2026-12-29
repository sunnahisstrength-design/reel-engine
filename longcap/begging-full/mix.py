import os
"""voice (untouched timing) + vocals-only nasheed ducked under it + sound effects -> mix.wav"""
import json,subprocess,glob,sys,hashlib
import numpy as np
SR=48000
ENG=os.environ.get('ENG','/home/user/reel-engine/')
def rd(p,ss=0):
    b=subprocess.run(['ffmpeg','-v','error','-ss',str(ss),'-i',p,'-ac','2','-ar',str(SR),'-f','f32le','-'],capture_output=True).stdout
    return np.frombuffer(b,np.float32).reshape(-1,2).copy()
db=lambda v:10**(v/20)
P=json.load(open('plan.json')); N=P['frames']*1600
voice=rd(os.environ.get('VOICE','/home/user/an/cut1/proxy.mp4')); M=P['src_frames']*1600; voice=np.pad(voice[:M],((0,max(0,M-len(voice))),(0,0)))
parts=[];p=0
for a,b in P['removed']+[[P['src_frames']]*2]:            # take the pauses out, 8 ms fades at each join
    q=voice[p*1600:a*1600].copy(); m=384
    if len(q)>2*m: q[:m]*=np.linspace(0,1,m)[:,None]**.5 if p else 1; q[-m:]*=np.linspace(1,0,m)[:,None]**.5
    parts.append(q); p=b
v=np.concatenate(parts).astype(np.float32); assert len(v)==N,(len(v),N)
bed=np.zeros((N,2),np.float32)
def lay(x,at,fi,fo,g):
    a=int(at*SR); x=x[:N-a].copy(); e=np.ones(len(x),np.float32); i,o=int(fi*SR),int(fo*SR)
    e[:i]*=np.sin(np.linspace(0,np.pi/2,i)); e[-o:]*=np.cos(np.linspace(0,np.pi/2,o)); bed[a:a+len(x)]+=x*e[:,None]*g
# usage: mix.py out.wav [second nasheed file | none] [gain dB] [start s in track]
A=sys.argv; OUT=A[1]; NAS=A[2]; G2=float(A[3]) if len(A)>3 else 0; S2=float(A[4]) if len(A)>4 else 0
def holes(x):                                            # short drop-outs in a recording: [(from, to) seconds]
    e=20*np.log10(np.sqrt((x[:len(x)//480*480].reshape(-1,960)**2).mean(1))+1e-7)
    med=np.median(np.lib.stride_tricks.sliding_window_view(np.pad(e,150,mode='edge'),301),1)[:len(e)]
    lo=e<med-9; o=[]; i=0
    while i<len(e):
        j=i
        while j<len(e) and lo[j]: j+=1
        if j-i>=3 and 1<i/100<len(e)/100-3: o.append((i/100,j/100))
        i=max(j,i+1)
    return o
new=lambda t:t-sum(min(b,t*30)-a for a,b in P['removed'] if a<t*30)/30     # old timeline second -> new
t1=new(33.9); t2=new(32.3); print('nasheed change at %.2f'%t2)
if NAS!='none':
    lay(rd(os.environ.get('NAS1','/home/user/an/hear1/px499769.mp3'))[:int(t1*SR)],0,.6,2.2,db(-.8))
    x=rd(NAS); m=int(.25*SR); c=np.linspace(0,np.pi/2,m,dtype=np.float32)[:,None]
    for p,q in reversed(holes(x)):                          # the recording drops out here: join across it
        L,R_=x[:int((p-.03)*SR)],x[int((q+.05)*SR)-m:]
        x=np.concatenate([L[:-m],L[-m:]*np.cos(c)+R_[:m]*np.sin(c),R_[m:]])
    x=x[int(S2*SR):]; need=N-int(t2*SR)
    assert len(x)>=need,'track too short by %.1f s'%((need-len(x))/SR)
    lay(x[:need],t2,1.8,2.5,db(G2))
# envelope of the voice -> duck
h=480; e=np.sqrt(np.mean(v[:N//h*h].reshape(-1,h*2)**2,1)); act=(20*np.log10(e+1e-6)>-38).astype(float)
g=np.zeros(len(act));c=0.
for i,a in enumerate(act): c+= (a-c)*(.12 if a>c else .018); g[i]=c
g=np.interp(np.arange(N),np.arange(len(g))*h,g)
BASE,DUCK=-11.,-7.
bed*=(db(BASE)*db(DUCK*g))[:,None].astype(np.float32)
fx=np.zeros((N,2),np.float32); used=set()
ix=json.load(open(ENG+'sfx/index.json'))['files']
pick=json.load(open('sfxpick.json'))
for k,s in enumerate(P['sfx']):
    fs=pick[s['tag']]; f,on=fs[k%len(fs)]; x=rd(ENG+''+f); used.add(f)
    x=x[int(on*SR):int((on+1.6)*SR)]; pk=np.abs(x).max()+1e-6; m=min(len(x),int(.25*SR)); x[-m:]*=np.linspace(1,0,m)[:,None]
    lead=.12 if s['tag'] in('whoosh','swoosh') else 0; a=max(0,int((s['t']-lead)*SR)); x=x[:N-a]
    fx[a:a+len(x)]+=x/pk*db(-13+s['g']*.6)
r=lambda x:20*np.log10(np.sqrt(np.mean(x**2))+1e-9)
sp=np.repeat(act,h)[:N]>0; sp=np.pad(sp,(0,N-len(sp)))
print('voice while speaking %.1f dB, bed under voice %.1f, bed in gaps %.1f'%(r(v[sp]),r(bed[sp]),r(bed[~sp])))
mix=v+bed+fx; print('peak %.2f'%np.abs(mix).max())
open('mix.f32','wb').write(mix.astype(np.float32).tobytes())
subprocess.run(['ffmpeg','-y','-v','error','-f','f32le','-ar',str(SR),'-ac','2','-i','mix.f32','-af','loudnorm=I=-14:TP=-1.2:LRA=9,aresample=48000','-c:a','pcm_s16le',OUT],check=True)
json.dump([dict(ix[f],file=f) for f in sorted(used)],open('sfx_used.json','w'),indent=1)
