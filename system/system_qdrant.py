"""Run the distro's dedicated Qdrant inside the service's private network."""
import http.client
import os
from pathlib import Path
import sys
import time

if __name__ == '__main__':
    key = Path('/etc/ridulian/qdrant.key').read_text().strip()
    if sys.argv[1:] == ['wait']:
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            api = http.client.HTTPConnection('127.0.0.1', 6333, timeout=1)
            try:
                api.request('GET', '/collections', headers={'api-key': key})
                if api.getresponse().status == 200:
                    sys.exit(0)
            except OSError:
                pass
            finally:
                api.close()
            time.sleep(0.15)
        sys.exit('Ridulian Qdrant did not become ready.')
    if sys.argv[1:] != ['start']:
        sys.exit('Expected start or wait.')
    data = Path('/etc/ridulian/storage-path').read_text().rstrip('\n')
    os.chdir(data)
    executable = '/usr/lib/ridulian-index/.runtime/bin/qdrant'
    # Supply the generated key only to this service. The service has its own loopback.
    os.execve(executable, [executable, '--disable-telemetry'], {
        'PATH': os.defpath, 'HOME': data,
        'QDRANT__SERVICE__HOST': '127.0.0.1', 'QDRANT__SERVICE__API_KEY': key,
        'QDRANT__STORAGE__STORAGE_PATH': data + '/storage',
        'QDRANT__STORAGE__SNAPSHOTS_PATH': data + '/snapshots',
        'QDRANT__CLUSTER__ENABLED': 'false', 'QDRANT__TELEMETRY_DISABLED': 'true',
    })
