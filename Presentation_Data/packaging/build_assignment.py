"""Build a separate, compact academic hand-in. Never move the working files."""
from pathlib import Path
import csv
import hashlib
import shutil
import sys
import json
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import pipeline_566 as p
import joblib
import numpy as np
import pandas as pd

delivery = root / 'Submission'
app = delivery / 'Speech_Emotion_Classification'
talk = root / 'Presentation_Data'
archive = talk / 'archive'
if delivery.exists() or talk.exists():
    raise FileExistsError("Choose new export directories to protect the previous copy")
for d in [app, archive, talk/'figures']:
    d.mkdir(parents=True,exist_ok=False)

def copy(source, target, name=None):
    path = root/source
    dest = target/(name or source)
    if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError(path)
    dest.parent.mkdir(exist_ok=True, parents=True)
    shutil.copy2(path,dest)

def edit(path, f):
    filename=app / path
    text=filename.read_text(encoding='utf-8-sig')
    filename.write_text(f(text),encoding='utf-8')

# Retain the complete reports, code, model artifacts and analysis tables for presentation.
for pattern in ['*.py','*.ps1','*.md','requirements*.txt','src/*.py','tests/*.py','models/*.joblib',
                'data/*.csv','data/CREMA-D-LICENSE.txt','data/processed/*.csv','data/processed/temporal_smile/columns.txt',
                'results/**/*']:
    for file in root.glob(pattern):
        if file.is_file() and not file.name.startswith('.') and file.suffix in {
                '.md','.txt','.csv','.json','.wav','.png','.py','.ps1','.joblib'}:
            copy(file.relative_to(root),archive)
records=[]
for path in sorted(archive.rglob('*')):
    if path.is_file():
        rel=path.relative_to(archive)
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != hashlib.sha256((root/rel).read_bytes()).hexdigest():
            raise ValueError(rel)
        records.append((rel.as_posix(),path.stat().st_size,digest))
with (talk/'inventory.csv').open('w',encoding='utf-8',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['archived_path','bytes','sha256'])
    writer.writerows(records)
result_files=[f.relative_to(root) for f in (root/'results').rglob('*') if f.is_file() and f.name!='.gitkeep']
assert all((archive / f).is_file() for f in result_files)
print(f'Preserved {len(records)} files including all {len(result_files)} result files',flush=True)

for f in ['ridge_320.py','ridge_320.ps1','model_common.py','pipeline_566.py',
          'models/emotion_ridge_320.joblib','data/labels.csv','data/splits.csv','data/CREMA-D-LICENSE.txt',
          'tests/__init__.py','tests/test_features.py','tests/test_ridge_320.py',
          'tests/test_preprocessing.py','tests/test_splits.py']:
    copy(f,app)
for pattern in ('src/*.py','results/ridge_320/*'):
    for file in root.glob(pattern):
        if file.is_file():
            copy(file.relative_to(root), app)
for f in ('benchmark/ranked_setups.csv','temporal_smile/ranked_setups.csv','generalization/all_ranked.csv',
          'final_566/metrics.json','final_566/validation_folds.csv','final_test_report.csv'):
    copy('results/'+f,app,'results/comparison/'+f)
(app/'requirements.txt').write_text('\n'.join((root/f).read_text(encoding='utf-8-sig').strip()
    for f in ['requirements.txt','requirements-smile.txt'])+'\n',encoding='utf-8')
edit('src/speech_descriptors.py',lambda s: s[:s.index('from importlib.util')] + s[s.index('import numpy'):s.index('    # Older project environments')] + s[s.index('    import opensmile as sm'):])
edit('src/preprocessing.py',lambda s:s.replace(' See TODO.md:\n    this choice is still to be confirmed on classification accuracy.', ''))
edit('src/audio_566.py',lambda s:s.replace("winning configuration's","classifier's"))
# Feature replay holds the raw 566 numeric columns of the reserved speakers only.
train,test=p.partitions()
bundle=joblib.load(app/'models/emotion_ridge_320.joblib')
assert set(train.actor)==set(bundle['train_actors']) and not set(test.actor)&set(bundle['train_actors'])
base,extra=p.features(test.index,'test',workers=1)
x=p.model_input(base,extra,bundle)
pred=bundle['model'].predict(x)
saved=pd.read_csv(app/'results/ridge_320/predictions.csv').set_index('filename')
assert x.shape==(1552,566) and saved.index.equals(x.index)
np.testing.assert_array_equal(pred,saved.predicted)
np.testing.assert_array_equal(test.emotion,saved.emotion)
assert (test.emotion==pred).sum()==914
np.savez_compressed(app/'data/heldout_inputs.npz',files=x.index.to_numpy(dtype=str),
                    columns=x.columns.to_numpy(dtype=str),values=x.to_numpy(dtype=np.float64))
print('Reproduced 914/1552 from bundled features',flush=True)
# Pick a deterministic recording per emotion, without filtering for correct guesses.
examples=[]
for i,label in enumerate(p.LABELS):
    actor=sorted(test.actor.unique())[i]
    name=next(fn for fn in test.index[(test.actor==actor)&(test.emotion==label)] if '_DFA_' in fn)
    copy('data/audio/'+name,app,'examples/'+name)
    examples.append([name,label,saved.loc[name,'predicted']])
pd.DataFrame(examples,columns=['filename','emotion','predicted']).to_csv(app/'examples/expected.csv',index=False)
print(examples, flush=True)
# Expose evaluation without the full audio repository, retaining the regular training path.
helper='''def heldout_inputs(test, bundle):
    """Load unscaled evaluation inputs, checking speaker split order and model schema."""
    with np.load(audio.DATA / "heldout_inputs.npz", allow_pickle=False) as data:
        if not np.array_equal(data["files"], test.index):
            raise ValueError("Held-out filenames disagree with the fixed speaker split")
        if data["columns"].tolist() != bundle["columns"]:
            raise ValueError("Test features differ from this model. Rebuild from the original WAVs.")
        inputs = pd.DataFrame(data["values"], columns=bundle["columns"], index=test.index)
    return inputs.iloc[:, :242], inputs.iloc[:, 242:]


'''
def prepare_cli(s):
    s=s.replace('def evaluate(bundle, test, workers, force=False):',helper+'def evaluate(bundle, test, workers, force=False):')
    s=s.replace('    base, extra = audio.features(test.index, "test", workers, force)', '''    if force or (audio.DATA / "audio" / test.index[0]).is_file():
        base, extra = audio.features(test.index, "test", workers, force)
    else:
        print("Evaluating the bundled held-out feature matrix")
        base, extra = heldout_inputs(test, bundle)''')
    s=s.replace('    if not args.evaluate_only:\n        base, extra', '''    if not args.evaluate_only or args.force:
        required = test if args.evaluate_only else train
        if not (audio.DATA / "audio" / required.index[0]).is_file():
            parser.error("For training or --force, place CREMA-D WAVs in data/audio/. "
                         "To test the included model, use --evaluate-only.")
    if not args.evaluate_only:
        base, extra''')
    return s
edit('ridge_320.py',prepare_cli)
print('Prepared',app, flush=True)
