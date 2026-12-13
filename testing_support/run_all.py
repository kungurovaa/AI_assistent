"""Reproduce V1, retrieval ablation, V2, metrics, extra probes and unit tests.
V1 source is isolated from V2; old modules and frozen benchmark remain unchanged.
"""
import json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
from hashlib import sha256
ROOT=Path(__file__).resolve().parents[1]; HERE=ROOT/'testing_support'

def run(args,log,env=None):
    with (HERE/log).open('w',encoding='utf-8') as f: subprocess.run([sys.executable,*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True,env=env)
    print('OK',log)

def sha(p):return sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()

def main():
    config=json.loads((HERE/'configuration.json').read_text(encoding='utf-8'))
    for section in ('v1','v2'):
        for name,digest in config[section]['code_sha256'].items():
            if sha(ROOT/name)!=digest: raise RuntimeError(f'Code differs from frozen {section}: {name}')
    for name,digest in config['inputs'].items():
        if sha(ROOT/name)!=digest: raise RuntimeError('Frozen input differs: '+name)
    with tempfile.TemporaryDirectory() as temp:
        dest=Path(temp)
        for name in config['v1']['code_sha256']:
            out=dest/name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,out)
        run(['benchmark_support/run_benchmark.py','--root',str(ROOT),'--project',str(dest),'--output',str(HERE/'raw_v1.json'),'--validation-output',str(HERE/'validation_v1.json')],'run_v1.log')
    run(['testing_support/run_v2.py','--stage','retrieval','--output',str(HERE/'raw_retrieval.json'),'--validation-output',str(HERE/'validation_retrieval.json')],'run_retrieval.log')
    run(['testing_support/run_v2.py','--stage','full'],'run_v2.log')
    run(['testing_support/metrics.py'],'metrics_log.txt')
    run(['testing_support/extra_probes.py'],'extra_probe_log.txt')
    run(['-m','unittest','discover','-s','tests','-v'],'regression_log.txt',env={**os.environ,'RAG_PROJECT_ROOT':str(ROOT)})
    run(['testing_support/plots.py'],'plots_log.txt')
    print('Done. The reproducible grades should match; timings can change.')

if __name__=='__main__':main()
