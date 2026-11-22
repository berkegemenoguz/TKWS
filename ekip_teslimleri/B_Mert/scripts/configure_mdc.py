#!/usr/bin/env python3
"""Enter your own MDC API key locally; the value is hidden and never printed."""
import getpass
import os
from pathlib import Path

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    target = root / '.local/mdc_api_key'
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        raise SystemExit('A local key already exists. Remove .local/mdc_api_key yourself before replacing it.')
    key = getpass.getpass('MDC API key (hidden, local only): ').strip()
    if not key or '\n' in key or '\r' in key:
        raise SystemExit('No valid key was entered.')
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(key + '\n')
    print('Local MDC key saved with owner-only file permissions. No archive was downloaded.')
