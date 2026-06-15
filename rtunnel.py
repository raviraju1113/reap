#!/usr/bin/env python3
"""Reverse SSH tunnel via Paramiko (works with broken/no-name container UIDs).

Run this INSIDE the container. It connects out to a target host (e.g. sc-vnc9)
and forwards: <target>:REMOTE_PORT  -->  back through this process  -->  127.0.0.1:LOCAL_PORT

So on sc-vnc9 you can then `curl http://localhost:REMOTE_PORT/...` and hit the
server listening on localhost:LOCAL_PORT inside this container.

Usage:
    python rtunnel.py ravir@sc-vnc9 --remote-port 8000 --local-port 8000
"""
import argparse
import getpass
import select
import socket
import sys
import threading

import paramiko


def handler(chan, host, port):
    sock = socket.socket()
    try:
        sock.connect((host, port))
    except Exception as e:
        print(f"[tunnel] forward to {host}:{port} failed: {e}")
        chan.close()
        return
    print(f"[tunnel] connection open {chan.origin_addr} -> {chan.getpeername()} -> {host}:{port}")
    while True:
        r, _, _ = select.select([sock, chan], [], [])
        if sock in r:
            data = sock.recv(4096)
            if len(data) == 0:
                break
            chan.send(data)
        if chan in r:
            data = chan.recv(4096)
            if len(data) == 0:
                break
            sock.send(data)
    chan.close()
    sock.close()
    print("[tunnel] connection closed")


def reverse_forward(transport, remote_port, local_host, local_port):
    transport.request_port_forward("", remote_port)
    print(f"[tunnel] listening on remote :{remote_port} -> {local_host}:{local_port}")
    while True:
        chan = transport.accept(1000)
        if chan is None:
            continue
        thr = threading.Thread(target=handler, args=(chan, local_host, local_port))
        thr.setDaemon(True)
        thr.start()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("destination", help="user@host of the target (e.g. ravir@sc-vnc9)")
    p.add_argument("--ssh-port", type=int, default=22)
    p.add_argument("--remote-port", type=int, default=8000, help="port opened on the target host")
    p.add_argument("--local-port", type=int, default=8000, help="port of the server inside this container")
    p.add_argument("--local-host", default="127.0.0.1")
    p.add_argument("--key", help="path to private key file (for non-interactive / no-password auth)")
    p.add_argument("--password", action="store_true", help="force password auth (prompt)")
    args = p.parse_args()

    user, _, host = args.destination.partition("@")
    if not host:
        host, user = user, getpass.getuser()

    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

    print(f"[tunnel] connecting to {user}@{host}:{args.ssh_port} ...")
    connect_kwargs = dict(hostname=host, port=args.ssh_port, username=user)
    if args.key:
        connect_kwargs["key_filename"] = args.key
        connect_kwargs["look_for_keys"] = False
        connect_kwargs["allow_agent"] = False
    elif args.password:
        connect_kwargs["password"] = getpass.getpass(f"{user}@{host} password: ")
        connect_kwargs["look_for_keys"] = False
        connect_kwargs["allow_agent"] = False
    try:
        client.connect(**connect_kwargs)
    except paramiko.AuthenticationException:
        # keys failed -> fall back to password
        connect_kwargs["password"] = getpass.getpass(f"{user}@{host} password: ")
        connect_kwargs["look_for_keys"] = False
        connect_kwargs["allow_agent"] = False
        client.connect(**connect_kwargs)

    transport = client.get_transport()
    transport.set_keepalive(30)
    print("[tunnel] connected. ctrl-c to stop.")
    try:
        reverse_forward(transport, args.remote_port, args.local_host, args.local_port)
    except KeyboardInterrupt:
        print("\n[tunnel] shutting down")
        sys.exit(0)


if __name__ == "__main__":
    main()
