import os
import sys
import subprocess
import threading

def run_hidden(cmd, log_callback=None, label="PROCESS", check=False, cwd=None, timeout=None, encoding="utf-8", errors="replace", env=None):
    """
    Runs a subprocess silently with startupinfo and creationflags on Windows.
    Streams stdout/stderr in real-time to the log_callback.
    """
    startupinfo = None
    creationflags = 0
    
    if sys.platform == "win32":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = 0 # Hides the window (SW_HIDE)
        creationflags = subprocess.CREATE_NO_WINDOW
        
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            startupinfo=startupinfo,
            creationflags=creationflags,
            cwd=cwd,
            text=True,
            encoding=encoding,
            errors=errors,
            env=env
        )
    except Exception as e:
        err_msg = f"[{label} ERROR] Failed to start process: {e}"
        if log_callback:
            log_callback(err_msg)
        if check:
            raise
        return subprocess.CompletedProcess(cmd, -1, stdout="", stderr=str(e))
        
    stdout_lines = []
    timed_out = threading.Event()
    timer = None
    if timeout is not None:
        def _terminate_on_timeout():
            timed_out.set()
            try:
                process.kill()
            except OSError:
                pass
        timer = threading.Timer(float(timeout), _terminate_on_timeout)
        timer.daemon = True
        timer.start()
    
    # Read output line by line in real-time
    try:
        while True:
            line = process.stdout.readline()
            if not line:
                break
            stripped = line.strip()
            if stripped:
                stdout_lines.append(stripped)
                if log_callback:
                    log_callback(f"[{label}] {stripped}")
        process.wait()
    finally:
        if timer is not None:
            timer.cancel()

    if timed_out.is_set():
        full_stdout = "\n".join(stdout_lines)
        if log_callback:
            log_callback(f"[{label} ERROR] Process timed out after {timeout} seconds.")
        if check:
            raise subprocess.TimeoutExpired(cmd, timeout, output=full_stdout)
        return subprocess.CompletedProcess(cmd, -1, stdout=full_stdout, stderr="Process timed out")

    ret_code = process.returncode
    
    full_stdout = "\n".join(stdout_lines)
    
    if ret_code != 0:
        err_msg = f"[{label} ERROR] Process failed with exit code {ret_code}."
        if log_callback:
            log_callback(err_msg)
        if check:
            raise subprocess.CalledProcessError(ret_code, cmd, output=full_stdout, stderr=full_stdout)
            
    return subprocess.CompletedProcess(cmd, ret_code, stdout=full_stdout, stderr="")

def run_ffmpeg(cmd, log_callback=None, **kwargs):
    """Run FFmpeg silently."""
    return run_hidden(cmd, log_callback=log_callback, label="FFMPEG", **kwargs)

def run_ffprobe(cmd, log_callback=None, **kwargs):
    """Run FFprobe silently."""
    return run_hidden(cmd, log_callback=log_callback, label="FFPROBE", **kwargs)

def run_demucs(cmd, log_callback=None, **kwargs):
    """Run Demucs silently."""
    return run_hidden(cmd, log_callback=log_callback, label="DEMUCS", **kwargs)

def run_edge_tts(cmd, log_callback=None, **kwargs):
    """Run Edge-TTS silently."""
    return run_hidden(cmd, log_callback=log_callback, label="EDGE-TTS", **kwargs)

def start_hidden_process(cmd, **kwargs):
    """Starts a hidden subprocess and returns the Popen object."""
    startupinfo = None
    creationflags = 0
    if sys.platform == "win32":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = 0
        kwargs["startupinfo"] = startupinfo
        kwargs["creationflags"] = kwargs.get("creationflags", 0) | subprocess.CREATE_NO_WINDOW
    return subprocess.Popen(cmd, **kwargs)
