"""
Command-line interface utility for elegant subprocess management with real-time output.
"""
import subprocess
import sys
import os
from typing import List, Optional, Callable, Dict, Union, IO
import shlex
import threading
import queue
from dataclasses import dataclass


@dataclass
class CommandResult:
    """Result container for command execution"""
    command: str
    exit_code: int
    stdout: List[str]
    stderr: List[str]
    success: bool


class CommandRunner:
    """
    A utility class for running command-line commands with advanced features:
    - Real-time output capture
    - Stream handling with callbacks
    - Timeout support
    - Cross-platform compatibility
    """
    def __init__(
        self,
        stdout_callback: Optional[Callable[[str], None]] = None,
        stderr_callback: Optional[Callable[[str], None]] = None,
        text_mode: bool = True,
        env: Optional[Dict[str, str]] = None,
        new_window: bool = False,
    ):
        self.stdout_callback = stdout_callback
        self.stderr_callback = stderr_callback
        self.text_mode = text_mode
        self.env = env
        self.new_window = new_window
        self.process: Optional[subprocess.Popen] = None
        self._stdout_queue: queue.Queue = queue.Queue()
        self._stderr_queue: queue.Queue = queue.Queue()
        self._stdout_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None

    def _read_stream(
        self, 
        stream: Optional[IO[bytes]], 
        queue: queue.Queue, 
        callback: Optional[Callable[[str], None]]
    ):
        """Read output stream and handle callbacks"""
        if not stream:
            return

        for line in iter(stream.readline, b'' if not self.text_mode else ''):
            if self.text_mode and isinstance(line, bytes):
                line = line.decode('utf-8', errors='replace')
            if line:
                stripped_line = line.rstrip('\n')
                queue.put(stripped_line)
                if callback:
                    callback(stripped_line)

        stream.close()

    def run(
        self,
        command: Union[str, List[str]],
        timeout: Optional[float] = None,
        cwd: Optional[str] = None,
        shell: bool = False
    ) -> CommandResult:
        """
        Run a command and capture output.

        Args:
            command: Command string or list of arguments
            timeout: Maximum execution time in seconds
            cwd: Working directory to run the command
            shell: Whether to use shell=True

        Returns:
            CommandResult object containing execution details
        """
        # Reset previous state
        self._stdout_queue = queue.Queue()
        self._stderr_queue = queue.Queue()

        # Prepare command
        if isinstance(command, str) and not shell:
            command = shlex.split(command)

        # Handle new window for Windows
        stdout = subprocess.PIPE
        stderr = subprocess.PIPE
        if self.new_window and os.name == 'nt':
            # Convert command to string for new window
            # Use cmd /c start to open new window
            if isinstance(command, list):
                command = ['cmd', '/c', 'start', 'cmd', '/k']+command
            else:
                cmd_str = command
                command = ['cmd', '/c', 'start', 'cmd', '/k', cmd_str]
            shell = False
            stdout = None
            stderr = None
        elif self.new_window:
            # For interactive commands on macOS/Linux, inherit the terminal so prompts are visible.
            stdout = None
            stderr = None

        try:
            # Start process
            self.process = subprocess.Popen(
                command,
                stdout=stdout,
                stderr=stderr,
                text=self.text_mode,
                env=self.env,
                cwd=cwd,
                shell=shell,
                bufsize=1,
                universal_newlines=self.text_mode
            )

            if self.new_window and os.name == 'nt':
                # For new window, return immediately as process is started
                return CommandResult(
                    command=' '.join(command) if isinstance(command, list) else command,
                    exit_code=0,
                    stdout=[],
                    stderr=[],
                    success=True
                )

            # Start output threads when streams are captured. Interactive commands inherit the terminal.
            if stdout is not None:
                self._stdout_thread = threading.Thread(
                    target=self._read_stream,
                    args=(self.process.stdout, self._stdout_queue, self.stdout_callback),
                    daemon=True
                )
                self._stdout_thread.start()
            if stderr is not None:
                self._stderr_thread = threading.Thread(
                    target=self._read_stream,
                    args=(self.process.stderr, self._stderr_queue, self.stderr_callback),
                    daemon=True
                )
                self._stderr_thread.start()

            # Wait for completion or timeout
            try:
                self.process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.process.kill()
                raise

            # Wait for output threads to finish
            if self._stdout_thread:
                self._stdout_thread.join()
            if self._stderr_thread:
                self._stderr_thread.join()

            # Collect output
            stdout = list(self._stdout_queue.queue)
            stderr = list(self._stderr_queue.queue)

            return CommandResult(
                command=' '.join(command) if isinstance(command, list) else command,
                exit_code=self.process.returncode,
                stdout=stdout,
                stderr=stderr,
                success=self.process.returncode == 0
            )

        finally:
            self.process = None

    def is_running(self) -> bool:
        """Check if command is currently running"""
        return self.process is not None and self.process.poll() is None

    def terminate(self) -> None:
        """Terminate the running process"""
        if self.is_running() and self.process:
            self.process.terminate()
            # Wait for threads to finish
            if self._stdout_thread and self._stdout_thread.is_alive():
                self._stdout_thread.join()
            if self._stderr_thread and self._stderr_thread.is_alive():
                self._stderr_thread.join()


def run_command(
    command: Union[str, List[str]],
    stdout_callback: Optional[Callable[[str], None]] = None,
    stderr_callback: Optional[Callable[[str], None]] = None,
    timeout: Optional[float] = None,
    cwd: Optional[str] = None,
    shell: bool = False,
    env: Optional[Dict[str, str]] = None,
    new_window: bool = False,
) -> CommandResult:
    """
    Convenience function to run a command with optional callbacks.

    Example:
        >>> def print_stdout(line):
        ...     print(f"Output: {line}")
        >>> result = run_command("echo hello", stdout_callback=print_stdout)
        >>> print(result.success)
        True
    """
    runner = CommandRunner(
        stdout_callback=stdout_callback,
        stderr_callback=stderr_callback,
        env=env,
        new_window=new_window,
    )
    return runner.run(command, timeout=timeout, cwd=cwd, shell=shell)


if __name__ == "__main__":
    # Example usage
    def print_stdout(line):
        print(f"\033[92mSTDOUT: {line}\033[0m")

    def print_stderr(line):
        print(f"\033[91mSTDERR: {line}\033[0m")

    try:
        result = run_command(
            "python -m lerobot.teleoperate --robot.type=stretch --teleop.type=gamepad --display_data=true",
            stdout_callback=print_stdout,
            stderr_callback=print_stderr,
            shell=True
        )
        print(f"\nCommand completed with exit code {result.exit_code}")
        print(f"Success: {result.success}")
    except Exception as e:
        print(f"Error running command: {e}")