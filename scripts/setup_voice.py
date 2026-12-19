"""Compatibility entrypoint for the interactive installer."""
from pathlib import Path
import runpy
import sys

if __name__ == '__main__':
    args=sys.argv[1:]
    if args and not args[0].startswith('-'):
        sys.argv[1:]=['--project', *args]
    runpy.run_path(str(Path(__file__).resolve().parents[1]/'install.py'),run_name='__main__')
