import os, sys, tempfile
from pathlib import Path
import pytest

original = os.mkdir
def mkdir(path, mode=0o777, *, dir_fd=None):
    return original(path, 0o777 if mode == 0o700 else mode, dir_fd=dir_fd)
os.mkdir = mkdir
tempfile.tempdir = str(Path(sys.argv[1]).resolve())
raise SystemExit(pytest.main(sys.argv[2:]))
