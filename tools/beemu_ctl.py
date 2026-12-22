#!/usr/bin/env python3
"""Send commands to a running beemu's control port (beemu --control PORT).

    tools/beemu_ctl.py [--port 5555] 'status' 'screenshot /tmp/s.png' 'moveto 20 10' 'click'
    echo 'type ls -l\\n' | tools/beemu_ctl.py --port 5555 -

Each argument (or each stdin line with '-') is one command; its reply line is printed. Exits 1 if any
reply starts with "err". As a module: Beemu(port).cmd("status") -> reply string.
"""
import socket
import sys


class Beemu:
    def __init__(self, port=5555, host="127.0.0.1", timeout=120):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.buf = b""

    def cmd(self, line):
        self.sock.sendall(line.encode() + b"\n")
        while b"\n" not in self.buf:
            data = self.sock.recv(4096)
            if not data:
                raise ConnectionError("beemu closed the connection")
            self.buf += data
        reply, self.buf = self.buf.split(b"\n", 1)
        return reply.decode(errors="replace")

    def close(self):
        self.sock.close()


def main(argv):
    port = 5555
    if len(argv) >= 2 and argv[0] == "--port":
        port = int(argv[1])
        argv = argv[2:]
    if not argv:
        print(__doc__.strip())
        return 2
    lines = [l.rstrip("\n") for l in sys.stdin] if argv == ["-"] else argv
    b = Beemu(port)
    bad = False
    for line in lines:
        if not line.strip():
            continue
        reply = b.cmd(line)
        print(reply)
        bad |= reply.startswith("err")
    b.close()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
