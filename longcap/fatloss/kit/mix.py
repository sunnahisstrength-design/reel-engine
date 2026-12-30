"""voice (breaths turned down) + room tone in the holds + "bro, what" + voices-only nasheed + effects -> mix.wav"""
import json,os,subprocess,re,wave,numpy as np
ENG=os.environ.get('ENG','/home/user/reel-engine')
SR=48000;P=json.load(open('plan.json'));N=P['frames']*1600;db=lambda v:10**(v/20)
w=wave.open('voice_c.wav');V=np.frombuffer(w.readframes(w.getnframes()),np.int16)/32768
raw=lambda f,ss,t:np.frombuffer(subprocess.run(['ffmpeg','-v','error','-ss',str(ss),'-t',str(t),'-i',f,'-ac','1','-ar',str(SR),'-f','f32le','-'],capture_output=True).stdout,np.float32).copy()
room=raw(*P['room'])
out=[];p=0
for i,s in enumerate(P['segs']):
    n=s['n']*1600;out.append(V[p:p+n]);p+=n;h=int(P['hold'].get(str(i),0))*1600
    if h:
        r=np.resize(room,h);m=400;r[:m]*=np.linspace(0,1,m);r[-m:]*=np.linspace(1,0,m);out.append(r)
v=np.concatenate(out);assert len(v)==N,(len(v),N)
for x in P.get('react',[]):                                                       # a famous clip's own sound, matched to the voice
    q=raw(x['file'],x.get('ss',0),x['d']);q*=db(x.get('g',-.5))*np.sqrt((v[np.abs(v)>.02]**2).mean())/np.sqrt((q[np.abs(q)>.02]**2).mean());q[-960:]*=np.linspace(1,0,960)
    a=x['f']*1600;v=v.copy();v[a:a+len(q)]+=q[:N-a]
bd=P.get('bed') or dict(id='px499769',ss=.24);bed=raw('../snd/'+bd['id'],bd['ss'],N/SR+.1)[:N].astype(np.float64);bed*=db(-17)/np.sqrt((bed**2).mean());f=int(.5*SR);bed[:f]*=np.linspace(0,1,f);f=int(1.2*SR);bed[-f:]*=np.linspace(1,0,f)
h=480;act=(20*np.log10(np.sqrt((v[:N//h*h].reshape(-1,h)**2).mean(1))+1e-7)>-38).astype(float);g=np.zeros(len(act));c=0.
for i,q in enumerate(act): c+=(q-c)*(.012 if q>c else .006);g[i]=c
G=-12.2-1.8*np.interp(np.arange(N),np.arange(len(g))*h,g);bed*=db(G)                # one unbroken take from first frame to last; it only breathes 1.8 dB under the voice
assert len(bed)==N,'background is shorter than the reel'
q=20*np.log10(np.sqrt((bed[int(.6*SR):N-int(1.3*SR)][:(N-int(2*SR))//4800*4800].reshape(-1,4800)**2).mean(1))+1e-9);assert q.min()>np.median(q)-15,('background drops out',q.min(),np.median(q))
print('background: quietest 0.1 s is %.1f dB under its middle level, fastest level change %.1f dB per second'%(np.median(q)-q.min(),np.abs(np.diff(G[::480])).max()*100))
def lufs(x):
    x.astype(np.float32).tofile('l.f32');return float(re.findall(r'I:\s+(-?[\d.]+) LUFS',subprocess.run(['ffmpeg','-hide_banner','-nostats','-f','f32le','-ar',str(SR),'-ac','1','-i','l.f32','-af','ebur128','-f','null','-'],capture_output=True,text=True).stderr)[-1])
Lv,Lb=lufs(v),lufs(bed);U=os.environ.get('UNDER','24')                                  # UNDER: how far the nasheed sits below the voice, in loudness as heard, the same for every track
if U: bed*=db(Lv-float(U)-Lb)
print('loudness: voice %.1f, nasheed %.1f under it%s'%(Lv,Lv-Lb,', now %s under it'%U if U else ''))
sp=np.repeat(act,h)>0;r=lambda x:20*np.log10(np.sqrt((x**2).mean())+1e-9);print('voice %.1f  nasheed under voice %.1f  in pauses %.1f'%(r(v[:len(sp)][sp]),r(bed[:len(sp)][sp]),r(bed[:len(sp)][~sp])))
fx=np.zeros(N);pick=json.load(open(ENG+'/longcap/begging-full/sfxpick.json'));used=set()
for k,s in enumerate(P['sfx']):
    fs=pick[s['tag']];f,on=fs[k%len(fs)];x=raw(ENG+'/'+f,on,1.6);used.add(f);m=min(len(x),12000);x[-m:]*=np.linspace(1,0,m)
    a=max(0,int((s['t']-(.12 if 'oosh' in s['tag'] else 0))*SR));x=x[:N-a];fx[a:a+len(x)]+=x/(np.abs(x).max()+1e-6)*db(-13+s['g']*.6)
m=v+bed+fx;m.astype(np.float32).tofile('m.f32')
I=float(re.findall(r'I:\s+(-?[\d.]+) LUFS',subprocess.run(['ffmpeg','-hide_banner','-nostats','-f','f32le','-ar',str(SR),'-ac','1','-i','m.f32','-af','ebur128','-f','null','-'],capture_output=True,text=True).stderr)[-1])
subprocess.run(['ffmpeg','-y','-v','error','-f','f32le','-ar',str(SR),'-ac','1','-i','m.f32','-af',f'volume={-14.2-I:.2f}dB,alimiter=limit=0.86:attack=4:release=60:level=disabled','-ac','2','-c:a','pcm_s16le','mix.wav'],check=True);print('gain',-14.2-I,sorted(used))
