"""Turn a vocal recording that was chopped on a fixed grid into one flowing take: every chord is held longer (time-stretch, same pitch) and melts into the next."""
import subprocess,sys,numpy as np
SR=48000
def rd(f): return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f,'-ac','2','-ar',str(SR),'-f','f32le','-'],capture_output=True).stdout,np.float32).reshape(-1,2)
def stretch(x,n):
    r=len(x)/n
    b=subprocess.run(['ffmpeg','-v','error','-f','f32le','-ar',str(SR),'-ac','2','-i','-','-af',f'rubberband=tempo={r:.6f}:transients=smooth:window=long:channels=together','-f','f32le','-'],input=x.astype(np.float32).tobytes(),capture_output=True).stdout
    y=np.frombuffer(b,np.float32).reshape(-1,2)
    return np.pad(y[:n],((0,max(0,n-len(y))),(0,0)))
def flow(x,a,dur,grid=1.5,mel=.75,off=.02):
    import cuts
    d,p=cuts.edges(x.mean(1),6); E_=[t for t,_ in p]
    half=[t for t in E_ if abs((t-off)/grid%1-.5)<.06]
    k0,k1=int(a/grid),int((a+dur)/grid)+2
    T=sorted([k*grid+off for k in range(k0,k1+1)]+[round((t-off)/(grid/2))*grid/2+off for t in half if k0*grid<t<k1*grid])
    # equal neighbours (no cut heard between them) stay together
    T=[t for i,t in enumerate(T) if i in(0,len(T)-1) or any(abs(t-e)<.12 for e in E_)]
    out=np.zeros((int((T[-1]-T[0]+4)*SR),2),np.float32); W=np.zeros(len(out),np.float32)
    for t,u in zip(T,T[1:]):
        L=u-t; m=min(mel,L*.8); c=x[int((t+.05)*SR):int((u-.06)*SR)]
        q=np.sqrt((c**2).mean(1)); s=1440; q=np.convolve(q,np.ones(s)/s,'same'); ok=np.where(q>q.max()*.25)[0]; c=c[ok[0]:ok[-1]]   # leave out any drop-out at the end
        n=int((L+m)*SR)+960; y=stretch(c,n+4800)[2400:2400+n]
        y=y/np.sqrt((y**2).mean()+1e-9)
        f=int(m*SR); e=np.ones(n,np.float32); r=np.sin(np.linspace(0,np.pi/2,f))**1; e[:f]*=r; e[-f:]*=r[::-1]
        i=int((t-T[0])*SR); out[i:i+n]+=y*e[:,None]; W[i:i+n]+=e**2
    out/=np.sqrt(np.maximum(W,.3))[:,None]
    i=int((a-T[0]+1)*SR); out=out[max(0,i-SR):][:int(dur*SR)]
    # soft hall: a second of the same voices behind it, so nothing between two chords is ever empty
    from scipy.signal import fftconvolve
    rng=np.random.default_rng(3); n=int(1.1*SR); w=np.sin(np.linspace(0,np.pi,n)**1)**1.0; w*=np.exp(-np.linspace(0,1.6,n))
    wet=np.stack([fftconvolve(out[:,c],rng.normal(size=n)*w,'full')[int(.35*SR):][:len(out)] for c in(0,1)],1)
    rms=lambda q:np.sqrt((q**2).mean()); out=out/rms(out)+wet/rms(wet)*.85
    # even out the level slowly (1 s)
    lv=np.sqrt(np.maximum(fftconvolve((out**2).mean(1),np.hanning(SR)/np.hanning(SR).sum(),'same'),1e-6))
    lv[:SR//2]=lv[SR//2]; lv[-SR//2:]=lv[-SR//2]
    return (out/lv[:,None]**.8).astype(np.float32),T
if __name__=='__main__':
    src,o,a,dur=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4])
    y,T=flow(rd(src),a,dur); y*=.07/np.sqrt((y**2).mean()); print(len(T),'chords',y.shape[0]/SR,'peak',np.abs(y).max())
    subprocess.run(['ffmpeg','-y','-v','error','-f','f32le','-ar',str(SR),'-ac','2','-i','-','-c:a','pcm_s16le',o],input=y.astype(np.float32).tobytes(),check=True)
