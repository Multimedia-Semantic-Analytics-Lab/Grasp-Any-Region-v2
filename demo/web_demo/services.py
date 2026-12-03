#!/usr/bin/env python3
"""Manage this demo's persistent tmux vLLM services: start / status / stop."""
import argparse
import json
from pathlib import Path
import shlex
import socket
import subprocess
import sys
from urllib.parse import urlsplit

from paths import RUNTIME_DIR
from vllm_client import DEFAULT_SERVICES, VLLMEngine, load_services

HERE = Path(__file__).resolve().parent


def session_name(key):
    return 'gar-demo-' + key


def exists(name):
    return subprocess.run(['tmux','has-session','-t',name],capture_output=True).returncode == 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['start','status','stop'])
    parser.add_argument('models',nargs='*',help='Model IDs; omit to operate on all configured models')
    parser.add_argument('--config',type=Path,default=DEFAULT_SERVICES)
    args=parser.parse_args()
    services=load_services(args.config)
    keys=args.models or list(services)
    if any(key not in services for key in keys):
        parser.error('Unknown model ID')
    if args.action=='status':
        engine=VLLMEngine({key:services[key] for key in keys})
        try: print(json.dumps(engine.status(),ensure_ascii=False,indent=2))
        finally: engine.close()
        return
    for key in keys:
        name=session_name(key)
        if args.action=='stop':
            if exists(name):
                # Deliver Ctrl-C to vLLM for orderly worker shutdown.
                subprocess.run(['tmux','send-keys','-t',name,'C-c'],check=True)
                print(key, 'shutdown requested')
            continue
        if exists(name):
            print(key,'session already exists; use status to check readiness')
            continue
        endpoint=urlsplit(services[key]['base_url'])
        if endpoint.hostname not in ('localhost','127.0.0.1'):
            raise SystemExit(f'{key}: remote endpoint must be started on its host')
        with socket.socket() as probe:
            try: probe.bind(('127.0.0.1',endpoint.port))
            except OSError: raise SystemExit(f'{key}: port {endpoint.port} is occupied; no service replaced')
        logs=RUNTIME_DIR/'logs';logs.mkdir(parents=True,exist_ok=True)
        command=[sys.executable,str(HERE/'serve_vllm.py'),key,'--config',str(args.config.resolve())]
        shell='exec '+shlex.join(command)+' >> '+shlex.quote(str(logs/(key+'.log')))+' 2>&1'
        subprocess.run(['tmux','new-session','-d','-s',name,shell],check=True)
        print(key,'starting on GPU',services[key]['gpu'],'log:',logs/(key+'.log'))


if __name__=='__main__': main()
