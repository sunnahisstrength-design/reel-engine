"""Final render of one reel in every version. Run inside the reel's working folder (files of this kit + the reel's own cut.json, reel.json, plan_*.json).
reel.json: {"pops":[{"bg","clip","frames","lead","out"}],"versions":[{"id","folder","name"}]}"""
import json,os,shutil,subprocess,sys
E=os.environ;ENG=E['ENG'];J=json.load(open('reel.json'));sh=lambda *a,**k:subprocess.run([sys.executable,*map(str,a)],check=True,env={**E,**k})
sh('base.py');sh('breaths.py')
for p in J.get('pops',[]): sh('pop.py',p['bg']+'.mp4',p['clip'],p['frames'],p['lead'],'../rvm.onnx',p['out']+'.mp4',p.get('skip',0),p.get('spring',7))
for v in J['versions']:
    shutil.copy(f"plan_{v['id']}.json",'plan.json');sh('mix.py');c=subprocess.run([sys.executable,'check.py'],capture_output=True,text=True,env=E).stdout;print(c)
    if 'cuts on voice: 0' not in c: raise SystemExit('a cut lands on the voice')
    sh('rend.py',SIZE=E.get('SIZE','1080x1920'),CRF='14',OCRF='17',OUT=f"out_{v['id']}.mp4")
