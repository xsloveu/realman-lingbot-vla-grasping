from scripts.cli_utils import run_command
from sys import executable as PYTHON
MODULE="lerobot.find_cameras"
run_command([PYTHON,'-m',MODULE,'opencv'],new_window=True)
