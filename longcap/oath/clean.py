"""Take the phone notification (121.3-122.7) and the doorbell (156.97-158.15) out from under the voice. in.wav -> clean.wav (48k mono)"""
import sys,subprocess,wave,numpy as np
from scipy.signal import stft,istft
from scipy.ndimage import median_filter,gaussian_filter1d
SR=48000;src,dst=sys.argv[1:3]
x=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',src,'-map','0:a:0','-ac','1','-ar',str(SR),'-f','f32le','-'],capture_output=True).stdout,np.float32).astype(float).copy()
def region(a,b,fn,n=2048,hop=256,fade=.02):
    p=int(.5*SR);i,j=int(a*SR)-p,int(b*SR)+p;y=x[i:j]
    f,t,S=stft(y,SR,nperseg=n,noverlap=n-hop);S=fn(f,t+a-.5,S);z=istft(S,SR,nperseg=n,noverlap=n-hop)[1][:len(y)]
    m=np.zeros(len(y));k=int(fade*SR);m[p:-p]=1;m[p-k:p]=np.linspace(0,1,k);m[-p:-p+k]=np.linspace(1,0,k);x[i:j]=y*(1-m)+z*m
def ping(f,t,S):
    M=np.abs(S);out=S.copy()
    # (start,end,base frequency) of each note, ringing tails included
    for a,b,f0 in NOTES:
        T=np.where((t>a-.03)&(t<b+.03))[0]
        for h in range(1,10):
            c=f0*h;w=62 if h==1 else 50
            on=np.where(np.abs(f-c)<w)[0];near=np.where((np.abs(f-c)>=w+15)&(np.abs(f-c)<w+230))[0]
            ref=np.median(M[np.ix_(near,T)],0)*1.1
            out[np.ix_(on,T)]*=np.minimum(1,ref/(M[np.ix_(on,T)]+1e-12))
    T=(t>121.45)&(t<121.845);H=f>430;A=np.abs(out);out*=np.where(H[:,None]&T[None],np.minimum(1,2e-4/(A+1e-12)),1)   # between two words: only the clicks of the notes are here
    return out
def notes(a,b):
    f,t,S=stft(x[int((a-.2)*SR):int((b+.2)*SR)],SR,nperseg=2048,noverlap=1792);t=t+a-.2;A=20*np.log10(np.abs(S)+1e-9)
    band=(f>560)&(f<1100);P=A[band]-median_filter(A,size=(25,1))[band];F=f[band];r=[]
    for i in range(len(t)):
        k=P[:,i].argmax()
        if a<t[i]<b: r.append((round(t[i],3),int(F[k]),round(P[k,i]),round(A[band][k,i])))
    return r
NOTES=[(121.14,121.47,493.88),(121.27,121.44,987.77),(121.42,121.64,739.99),(121.60,121.83,987.77),(121.79,122.12,932.33),(122.18,122.62,739.99),(122.35,122.44,932.33),(122.61,122.80,987.77)]
def bell(f,t,S):
    M=np.abs(S);cut=1640;lo=(f>300)&(f<1600)
    fr,tr,R=stft(x[int(140*SR):int(156.6*SR)],SR,nperseg=2048,noverlap=1792);RM=np.abs(R);e=np.sqrt((RM[lo]**2).mean(0));v=e>np.percentile(e,60)
    tilt=gaussian_filter1d(np.sqrt((RM[:,v]**2).mean(1))/np.sqrt((e[v]**2).mean()),6)   # how loud each high band is in this voice, against its low band
    T=np.where((t>156.93)&(t<158.17))[0];hi=np.where(f>=cut)[0];span=np.where(lo)[0];L=len(span)
    lift=gaussian_filter1d(np.abs(S[span]),8,axis=0)+1e-9
    for i in T:
        s=np.sqrt((M[span,i]**2).mean())
        q=S[span,i]/lift[:,i]*s                                    # flat copy of the voice's own fine structure
        S[hi,i]=q[(hi-hi[0])%L]*tilt[hi]*.8
    return S
if __name__=='__main__':
    if len(sys.argv)>3: [print(r) for r in notes(121.2,122.9)[::2]];sys.exit()
    o=x.copy();region(121.12,122.86,ping);region(156.925,158.17,bell)
    # the phone turned the voice down while the bell rang: bring those words back up
    LV=[(157.13,0),(157.3,13),(159.5,13),(159.75,5),(161,5)]
    n0=int(157*SR);tt=np.arange(n0,len(x))/SR;x[n0:]*=10**(np.interp(tt,[a for a,_ in LV],[b for _,b in LV])/20)
    w=wave.open(dst,'wb');w.setnchannels(1);w.setsampwidth(2);w.setframerate(SR);w.writeframes((np.clip(x,-1,1)*32767).astype(np.int16).tobytes())
    r=lambda y,a,b:20*np.log10(np.sqrt((y[int(a*SR):int(b*SR)]**2).mean())+1e-9)
    for a,b in [(154,155.5),(156.05,156.47),(156.89,157.0),(157.5,157.72),(157.75,158.02),(158.16,158.65),(158.76,159.46),(159.9,160.7),(120,121.3)]: print(a,b,round(r(o,a,b),1),round(r(x,a,b),1))
