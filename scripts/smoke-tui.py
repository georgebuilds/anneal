#!/usr/bin/env python3
"""Exercise the installed anneal CLI in a Unix pseudoterminal."""

import errno
import os
import pty
import select
import subprocess
import sys
import termios
import time


ENTER_ALT_SCREEN = b"\x1b[?1049h"
LEAVE_ALT_SCREEN = b"\x1b[?1049l"


def check_dashboard(binary, quit_key):
    env = dict(os.environ, ANNEAL_NO_GPU="1", TERM="xterm-256color")
    env.pop("NO_COLOR", None)
    master, slave = pty.openpty()
    try:
        termios.tcsetwinsize(slave, (24, 100))
        with subprocess.Popen(
            [binary, "train", "mlp", "--device=cpu", "--steps=1"],
            stdin=slave, stdout=slave, stderr=slave, env=env,
        ) as process:
            os.close(slave)
            slave = None
            output = bytearray()
            sent = False
            deadline = time.monotonic() + 20
            try:
                while time.monotonic() < deadline:
                    remaining = max(0, deadline - time.monotonic())
                    if not select.select([master], [], [], remaining)[0]:
                        break
                    try:
                        chunk = os.read(master, 8192)
                    except OSError as err:
                        if err.errno == errno.EIO:  # Linux reports the closed slave as EIO.
                            break
                        raise
                    if not chunk:
                        break
                    output.extend(chunk)
                    if not sent and b"anneal train" in output and ENTER_ALT_SCREEN in output:
                        os.write(master, quit_key)
                        sent = True
                status = process.wait(timeout=2)
                if not sent or status or LEAVE_ALT_SCREEN not in output:
                    raise AssertionError(f"key {quit_key!r}, status {status}, output {output!r}")
            finally:
                if process.poll() is None:
                    process.kill()
    finally:
        if slave is not None:
            os.close(slave)
        os.close(master)


if __name__ == "__main__":
    for key in (b"q", b"\x03"):
        check_dashboard(sys.argv[1], key)
    print("dashboard accepted q and Ctrl+C and restored the terminal")
