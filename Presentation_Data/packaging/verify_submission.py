from pathlib import Path
import os, re, csv, sys, tempfile, subprocess, zipfile, hashlib, json
from importlib import metadata
root=Path(__file__).resolve().parents[1]
app=root/'Submission'/'Speech_Emotion_Classification'
talk=root/'Presentation_Data'
z=app.with_suffix('.zip')
files=sorted(f for f in app.rglob('*') if f.is_file())
for md in [app/'README.md',app/'REPORT.md',talk/'README.md']:
    for url in re.findall(r'\]\(([^)]+)\)',md.read_text(encoding='utf-8-sig')):
        if not url.startswith(('https:','http:','#')):
            assert (md.parent/url).exists(), (md.name, url)
for f in files:
    assert not f.is_symlink() and not any(s.startswith('.') or s=='__pycache__' for s in f.relative_to(app).parts), f
    assert f.suffix in {'.png','.txt','.csv','.md','.json','.py','.npz','.wav','.joblib','.ps1'}
    if f.suffix in {'.py','.md','.csv','.txt','.ps1','.json'}:
        data=f.read_text(encoding='utf-8-sig')
        assert not re.search(r'(?i)[cd]:[\\/](users|projects)[\\/]|[.]validation[\\/]|github_pat_|ghp_',data), f
        if f.suffix=='.py':
            compile(data,str(f),'exec')
with zipfile.ZipFile(z,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as out:
    for f in files:
        out.write(f,f.relative_to(app.parent).as_posix())
temp=Path(tempfile.mkdtemp(prefix='teacher_replay_',dir=root/'.validation'))
with zipfile.ZipFile(z) as check:
    assert check.testzip() is None
    check.extractall(temp)
teacher=temp/app.name
print('ZIP',z,'files',len(files),'bytes',z.stat().st_size,'check',temp.name,flush=True)
for f in files:
    assert f.read_bytes()==(teacher/f.relative_to(app)).read_bytes()
env=os.environ.copy()
env['PYTHONNOUSERSITE']='1'
env['PYTHONPATH']=os.pathsep.join(str(root/q) for q in ['.validation/smile_arrow','.validation/smile/Lib/site-packages'])
def run(*args):
    proc=subprocess.run([sys.executable,'-B',*args],cwd=teacher,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
    if proc.stderr: print(proc.stderr[-1600:],flush=True)
    print(proc.stdout[-1300:],flush=True)
    proc.check_returncode()
    return proc.stdout
run('-c',"""import sys, pathlib, ridge_320, src, model_common, pipeline_566
from importlib.metadata import version
here=pathlib.Path.cwd()
for module in [src,ridge_320,model_common,pipeline_566]:
    assert pathlib.Path(module.__file__).is_relative_to(here)
for line in pathlib.Path('requirements.txt').read_text().splitlines():
    if '==' in line:
        pkg,v=line.split('==')
        assert version(pkg)==v,(pkg,v,version(pkg))
print('All pinned dependencies match. All project imports are from the extracted ZIP.')""")
out=run('ridge_320.py','--evaluate-only')
assert '914/1552' in out
for part in ('predictions.csv','classification_report.csv','confusion_matrix.csv','actor_scores.csv'):
    name='results/ridge_320/'+part
    assert (teacher/name).read_bytes()==(root/name).read_bytes(), name
expected=list(csv.DictReader((teacher/'examples/expected.csv').open()))
out=run('ridge_320.py','--predict',*['examples/'+r['filename'] for r in expected])
for row in expected:
    assert row['filename']+': '+row['predicted'] in out
run('-m','unittest','discover','-s','tests','-t','.')
print('All checks passed.',flush=True)
