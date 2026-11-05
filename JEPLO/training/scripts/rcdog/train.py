"""Train RCDog with the existing JEPLO runtime and local task configuration."""
import runpy
import sys
from runtime_bootstrap import ensure_training_runtime

training = ensure_training_runtime()
if '--task' not in sys.argv and not any(arg.startswith('--task=') for arg in sys.argv):
    sys.argv.extend(['--task', 'RCDog-Stage1-Flat'])
sys.path.insert(0, str(training/'scripts'))
runpy.run_path(str(training/'scripts/train.py'), run_name='__main__')
