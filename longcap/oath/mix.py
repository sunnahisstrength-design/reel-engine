"""Cleaned voice on the new timeline + comedy effects + voices-only nasheed under the serious part -> mix.wav"""
import os,subprocess,re,json,numpy as np,edl
SR=48000;D=os.environ['W']+'/';N=round(edl.DUR*30)*1600;db=lambda v:10**(v/20);n=edl.new
raw=lambda f,ss=0,t=300:np.frombuffer(subprocess.run(['ffmpeg','-v','error','-ss',str(ss),'-t',str(t),'-i',f,'-ac','1','-ar',str(SR),'-f','f32le','-'],capture_output=True).stdout,np.float32).astype(float).copy()
rms=lambda x:np.sqrt((x[np.abs(x)>.02]**2).mean())
parts=[]
for i,(a,b) in enumerate(edl.S):
    x=edl.V[round(a*SR):round(b*SR)].copy();m=240;x[:m]*=np.linspace(0,1,m);x[-m:]*=np.linspace(1,0,m);parts.append(x)
parts[0]*=db(-23+3)/rms(parts[0])*1.;talk=np.concatenate(parts[1:]);g=db(-20)/rms(talk);v=np.concatenate([parts[0]]+[p*g for p in parts[1:]])
v=np.pad(v,(0,max(0,N-len(v))))[:N];M=np.zeros(N)
def lay(name,t,gain,ss=0,d=9,out=.05):          # gain: peak in dB
    x=raw(D+name+'.snd',ss,d);x*=db(gain)/np.abs(x).max();o=int(out*SR);x[-o:]*=np.linspace(1,0,o);a=round(t*SR);x=x[:max(0,N-a)];M[a:a+len(x)]+=x
for q in json.load(open('fx.json')): lay(q['s'],n(q['t'])+q.get('d',0),q['g'],q.get('ss',0),q.get('len',9),q.get('out',.05))
a,b=round(n(edl.SER[0])*SR),round(n(117.12)*SR);bed=raw(D+'px499783.snd',json.load(open('look.json')).get('bed_in',1.1),(b-a)/SR+1)[:b-a];assert len(bed)==b-a
bed*=db(-25)/np.sqrt((bed**2).mean());f=int(2.5*SR);bed[:f]*=np.linspace(0,1,f);f=int(.03*SR);bed[-f:]*=np.linspace(1,0,f);bed*=np.linspace(.8,1.25,len(bed));M[a:b]+=bed
m=v+M;m.astype(np.float32).tofile('m.f32')
I=float(re.findall(r'I:\s+(-?[\d.]+) LUFS',subprocess.run(['ffmpeg','-hide_banner','-nostats','-f','f32le','-ar',str(SR),'-ac','1','-i','m.f32','-af','ebur128','-f','null','-'],capture_output=True,text=True).stderr)[-1])
subprocess.run(['ffmpeg','-y','-v','error','-f','f32le','-ar',str(SR),'-ac','1','-i','m.f32','-af',f'volume={-14.2-I:.2f}dB,alimiter=limit=0.86:attack=4:release=60:level=disabled','-ac','2','mix.wav'],check=True);print('gain %.1f'%(-14.2-I),'dur %.2f'%(N/SR))
