"""voice.wav -> voice_c.wav: breaths inside pauses are turned down to room level. Words, timing and the pauses themselves stay."""
import wave,numpy as np
v=np.frombuffer(wave.open('voice.wav').readframes(10**9),np.int16)/32768;h=480;n=len(v)//h
d=20*np.log10(np.sqrt((v[:n*h].reshape(n,h)**2).mean(1))+1e-7);sm=np.convolve(d,np.ones(3)/3,'same');g=np.zeros(n+1);i=0;c=0;tot=0
while i<n:
    if sm[i]>=-32: i+=1;continue
    j=i
    while j<n and sm[j]<-32:j+=1
    if j-i>=18:
        a=next((k for k in range(i+3,min(i+10,j)) if sm[k]<-50),i+10);b=j-7 if j<n else n
        if b>a and (d[a:b]>-56).sum()>=6:
            g[a:b]=np.minimum(0,-64-np.maximum.reduce([np.roll(d,q) for q in(-2,-1,0,1,2)])[a:b]);c+=1;tot+=(b-a)/100
            print('%.2f-%.2f max %.0f dB'%(a/100,b/100,d[a:b].max()))
    i=j
G=np.interp(np.arange(len(v))/h,np.arange(n+1)+.5,np.convolve(np.pad(g,2,'edge'),np.ones(5)/5,'valid'))
o=v*10**(G/20);w=wave.open('voice_c.wav','wb');w.setnchannels(1);w.setsampwidth(2);w.setframerate(48000);w.writeframes((np.clip(o,-1,1)*32767).astype(np.int16).tobytes());print(c,'breaths, %.1f s'%tot)
