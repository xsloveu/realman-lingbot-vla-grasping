from scripts.cli_utils import run_command
from sys import executable as PYTHON
MODULE="lerobot.find_port"
run_command([PYTHON,'-m',MODULE],new_window=True)