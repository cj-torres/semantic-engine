"""Provision Ridulian's service-owned database during Debian installation."""
import os
import grp
from pathlib import Path
import pwd
import secrets
import stat
import sys
import tempfile


def provision(data, control, account):
    group = grp.getgrgid(account.pw_gid)
    if (account.pw_name != 'ridulian' or account.pw_uid == 0 or group.gr_name != 'ridulian'
            or account.pw_dir != '/nonexistent' or account.pw_shell != '/usr/sbin/nologin'
            or any(member != 'ridulian' for member in group.gr_mem)
            or any(user.pw_gid == account.pw_gid and user.pw_name != 'ridulian' for user in pwd.getpwall())):
        raise ValueError('Ridulian requires a dedicated service account and group without desktop logins.')
    # Refuse pre-existing paths an unprivileged user could redirect during setup.
    if not data.is_absolute() or data.resolve() != data or data == Path('/'):
        raise ValueError('Choose a canonical absolute directory for the Ridulian database.')
    for ancestor in data.parents:
        info = ancestor.stat()
        if info.st_uid != 0 or info.st_mode & 0o022:
            raise ValueError('The storage parent and its ancestors must be administrator-owned and protected from writes.')
    location = control / 'storage-path'
    if location.exists() and location.read_text().rstrip('\n') != str(data):
        raise ValueError('An existing database location is recorded. Restore that choice or move the database offline first.')
    try:
        data.mkdir(mode=0o700)
    except FileExistsError:
        info = data.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != account.pw_uid or info.st_mode & 0o077:
            raise ValueError('Select an unused directory or the existing private Ridulian data directory.')
        if not location.exists() and any(data.iterdir()):
            raise ValueError('Refusing to adopt an unregistered nonempty directory.')
    else:
        os.chown(data, account.pw_uid, account.pw_gid)
    if not location.exists():
        with tempfile.NamedTemporaryFile(mode='w', dir=control, delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(str(data) + '\n')
        tmp.chmod(0o644)
        tmp.replace(location)
    key = control / 'qdrant.key'
    if key.exists():
        info = key.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_gid != account.pw_gid
                or stat.S_IMODE(info.st_mode) != 0o640 or not key.stat().st_size):
            raise ValueError('Expected a root-owned 0640 Qdrant key readable by the Ridulian service group.')
    else:
        with tempfile.NamedTemporaryFile(mode='w', dir=control, delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(secrets.token_hex(32) + '\n')
        os.chown(tmp, 0, account.pw_gid)
        tmp.chmod(0o640)
        tmp.replace(key)


if __name__ == '__main__':
    if len(sys.argv) != 2 or '\n' in sys.argv[1]:
        sys.exit('Supply one data directory.')
    try:
        provision(Path(sys.argv[1]), Path('/etc/ridulian'), pwd.getpwnam('ridulian'))
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(str(exc))
