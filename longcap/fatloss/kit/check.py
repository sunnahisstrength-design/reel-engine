"""every join in the finished file: loudest 10 ms within 30 ms either side of the cut; picture/sound length"""
import json,subprocess,numpy as np,wave
P=json.load(open('plan.json'));r=lambda f:np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f,'-ac','1','-ar','48000','-f','f32le','-'],capture_output=True).stdout,np.float32)
v=np.frombuffer(wave.open('voice_c.wav').readframes(10**9),np.int16)/32768;p=0;bad=0
db=lambda x:20*np.log10(np.sqrt((x[:len(x)//480*480].reshape(-1,480)**2).mean(1))+1e-7).max()
for i,s in enumerate(P['segs']):
    a,b=p*1600,(p+s['n'])*1600;p+=s['n'];d=(db(v[a:a+1440]),db(v[b-1440:b]));f=max(d)>-45;bad+=f
    print(i,'in %.0f dB  out %.0f dB'%d,'<-- VOICE?' if f else '')
print('cuts on voice:',bad,'| loud speech',round(db(v)))
