"""Hold the shared physical-GPU lock throughout validation or foreground evaluation."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from contextlib import ExitStack
from common import ROOT,GPU_UUID


def main():
    if not GPU_UUID or os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU_UUID:
        raise RuntimeError('GPU binding is missing or inconsistent')
    args=sys.argv[1:]
    if '--background' in args:
        raise ValueError('Use a detached parent supervising this foreground launcher so the GPU lock remains held')
    directory=ROOT.parent/'.gmae_mask75_gpu_locks';directory.mkdir(exist_ok=True)
    path=directory/f'{GPU_UUID}.lock'
    with ExitStack() as stack:
        inherited=os.environ.get('GMAE_EVAL_GPU_LOCK_FD')
        if inherited is not None:
            fd=int(inherited)
            actual=os.fstat(fd);expected=path.stat()
            if (actual.st_dev,actual.st_ino)!=(expected.st_dev,expected.st_ino):
                raise RuntimeError('Inherited GPU lock does not refer to the bound physical GPU')
            if Path(f'/proc/self/fd/{fd}').resolve()!=path.resolve():
                raise RuntimeError('Inherited GPU lock path differs')
        else:
            lock=stack.enter_context(path.open('a'));fd=lock.fileno()
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        from controller import assert_idle
        assert_idle()
        script='validate_and_seal.py' if args==['--validate-and-seal'] else 'controller.py'
        forwarded=[] if script=='validate_and_seal.py' else args
        result=subprocess.run([sys.executable,'-u',str(ROOT/'source'/script),*forwarded],pass_fds=(fd,))
        raise SystemExit(result.returncode)


if __name__=='__main__':main()
