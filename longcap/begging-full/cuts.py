import subprocess,numpy as np,sys
def rd(f):
    if f.endswith('.npy'): return np.load(f).astype(np.float32)
    return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f,'-ac','1','-ar','48000','-f','f32le','-'],capture_output=True).stdout,np.float32)
def edges(x,thr=5.0):
    """hard steps: mean change (dB) of the loud bands between 60 ms before and 60 ms after a point"""
    n=2880; hop=960; w=np.hanning(n)
    F=np.stack([np.abs(np.fft.rfft(x[i:i+n]*w)) for i in range(0,len(x)-n,hop)])
    fr=np.fft.rfftfreq(n,1/48000); ed=np.geomspace(80,5000,30); B=np.stack([np.sqrt((F[:,(fr>=a)&(fr<b)]**2).sum(1)+1e-9) for a,b in zip(ed,ed[1:]) if ((fr>=a)&(fr<b)).any()],1)
    L=20*np.log10(B+1e-4); top=np.percentile(L,95); L=np.maximum(L,top-45)
    d=np.abs(L[3:]-L[:-3]).mean(1); lv=20*np.log10(B.sum(1)+1e-4); 
    pk=[i for i in range(2,len(d)-2) if d[i]>=thr and d[i]==d[max(0,i-8):i+9].max()]
    return d,[(round((i+3)*hop/48000,2),round(float(d[i]),1)) for i in pk]
if __name__=='__main__':
    for f in sys.argv[1:]:
        x=rd(f); d,p=edges(x); print(f.split('/')[-1],'%.0fs'%(len(x)/48000),'edges/min %.1f'%(len(p)/(len(x)/48000)*60),'p95 %.1f p99 %.1f max %.1f'%(np.percentile(d,95),np.percentile(d,99),d.max()),p[:12])
