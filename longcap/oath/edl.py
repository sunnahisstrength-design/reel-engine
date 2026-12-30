"""Timeline: which seconds of the talking clip are kept, captions, effects. All times below are seconds of the talking clip."""
import json,wave,numpy as np
SR=48000;FPS=30
w=wave.open('clean.wav');V=np.frombuffer(w.readframes(w.getnframes()),np.int16)/32768.
SER=(75.2,117.1)            # the serious part: longer pauses stay, for the suspense
T0,T1=26.75,160.95          # end of the shared video / last word
def runs():
    h=240;e=20*np.log10(np.sqrt((V[:len(V)//h*h].reshape(-1,h)**2).mean(1))+1e-9);on=e>-44;r=[]
    for i in np.where(on)[0]:
        t=i*h/SR
        if t<T0-.3 or t>T1: continue
        if r and t-r[-1][1]<.16: r[-1][1]=t+h/SR
        else: r.append([t,t+h/SR])
    return [q for q in r if q[1]-q[0]>.07]
CUT=json.load(open('cut.json'))     # stretches taken out on purpose
def segs():
    R=[q for q in runs() if not any(a<=q[0] and q[1]<=b for a,b in CUT['drop'])];S=[[T0,None]]
    for (a,b),(c,d) in zip(R,R[1:]):
        g=c-b;ser=SER[0]<b<SER[1];cap=1.0 if ser else .36
        hold=[k for s,k in CUT['hold'] if b-.3<s<c+.3]
        if hold: cap=hold[0]
        if g>cap+.08: S[-1][1]=b+cap*.55;S.append([c-cap*.45,None])
    S[-1][1]=T1
    return [(round(a*FPS)/FPS,round(b*FPS)/FPS) for a,b in S]
S=[(0,T0)]+segs();S[0]=(0,S[1][0]);S[1]=S[1]
def new(t):
    o=0
    for a,b in S:
        if t<a: return o
        if t<=b: return o+t-a
        o+=b-a
    return o
DUR=sum(b-a for a,b in S)
def words():
    W=json.load(open('words.json'));W=W if isinstance(W,list) else W['words'];p=26.8;o=[]
    F=json.load(open('fix.json'))
    for x in W:
        s=x.get('s') or p;e=x.get('e') or s+.15;p=e
        if s<26.6 or any(a<=s<b for a,b,_ in F): continue
        if s<T1: o.append([s,e,x['t']])
    for a,b,l in F:
        l=[q.rsplit('@',1) for q in l.split()] ;t=[float(q[1]) for q in l]+[b]
        o+=[[t[i],min(t[i+1],t[i]+.6),q[0].replace('_',' ')] for i,q in enumerate(l)]
    C={'entrepreneurs':'entrepreneurs,','now':'Now,','there\'s':'There\'s','either':'Either','is':'is','this':'This','when':'When','but':'But','and':'and','not':'not'}
    for q in o:
        k=q[2]
        if k=='now' or k=="there's" or (k=='this' and 118<q[0]<118.2) or (k=='when' and q[0]>124) or (k=='either' and 62.5<q[0]<63.6): q[2]=C[k]
    return sorted(o)
if __name__=='__main__':
    print('raw %.1f -> %.1f s, %d pieces'%(len(V)/SR,DUR,len(S)))
    for (a,b),(c,d) in zip(S,S[1:]): print('%.2f->%.2f'%(b,c),end='  ')
    lv=lambda t:20*np.log10(np.sqrt((V[int((t-.012)*SR):int((t+.012)*SR)]**2).mean())+1e-9)
    print('\ncuts on the voice:',[round(t,2) for s in S[1:] for t in s if t<T1 and lv(t)>-42])
    print(' '.join(q[2] for q in words()))
