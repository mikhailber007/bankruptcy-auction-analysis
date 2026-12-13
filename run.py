"""Полный повтор исследования из включенного снимка данных."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as cache:
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MPLCONFIGDIR=cache)
    for script, args in [('build.py',[str(root)]), ('audit_inputs.py',[]), ('price_bounds_check.py',[str(root)]), ('desc.py',[str(root)]),
                         ('models.py',[str(root),'3']), ('report.py',[]), ('profile_bootstrap.py',[str(root)]),
                         ('relisting_check.py',[str(root)]), ('verify.py',[])]:
        print(f'Запуск {script}', flush=True)
        subprocess.run([sys.executable, str(root/script), *args], cwd=root, env=env, check=True)
