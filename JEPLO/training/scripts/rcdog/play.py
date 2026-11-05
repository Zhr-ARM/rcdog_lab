"""View a trained RCDog teacher/student policy in the native Isaac Sim window."""
import runpy
import os
import sys
from runtime_bootstrap import ensure_training_runtime

training = ensure_training_runtime()
os.environ['RCDOG_DEFAULT_TASK'] = 'RCDog-Stage1-Flat'
if '--num_envs' not in sys.argv and not any(arg.startswith('--num_envs=') for arg in sys.argv):
    sys.argv.extend(['--num_envs', '3'])
sys.path.insert(0, str(training/'scripts'))
runpy.run_path(str(training/'scripts/play.py'), run_name='__main__')
