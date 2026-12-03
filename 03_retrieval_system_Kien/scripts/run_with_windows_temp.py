import os, runpy, sys, tempfile
original = os.mkdir
def mkdir(path, mode=0o777, *, dir_fd=None):
    return original(path, 0o777 if mode == 0o700 else mode, dir_fd=dir_fd)
os.mkdir = mkdir
tempfile.tempdir = sys.argv.pop(1)
module = sys.argv.pop(1)
runpy.run_module(module, run_name="__main__", alter_sys=True)
