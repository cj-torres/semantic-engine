"""Linux credential and descriptor boundary for each socket-activated worker."""

import ctypes
import os
import pwd
import socket
import struct

_LIBC = ctypes.CDLL(None, use_errno=True)
_SO_PEERGROUPS = 59
_PR_SET_DUMPABLE = 4
_PR_SET_NO_NEW_PRIVS = 38


def _checked(result):
    if result == -1:
        number = ctypes.get_errno()
        raise OSError(number, os.strerror(number))


def peer_identity(connection):
    _, uid, gid = struct.unpack("iII", connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    # Python limits the getsockopt buffer to 1024 bytes. Linux permits many
    # more supplementary groups. SO_PEERGROUPS is the connecting credential,
    # including groups removed by a restricted login or added by a new login.
    groups = (ctypes.c_uint * os.sysconf("SC_NGROUPS_MAX"))()
    size = ctypes.c_uint(ctypes.sizeof(groups))
    _checked(_LIBC.getsockopt(connection.fileno(), socket.SOL_SOCKET, _SO_PEERGROUPS,
                              groups, ctypes.byref(size)))
    if size.value % ctypes.sizeof(ctypes.c_uint):
        raise ValueError("Could not establish the connecting groups.")
    return uid, gid, list(groups[:size.value // ctypes.sizeof(ctypes.c_uint)])


def seal_credentials():
    # Crossing between nonzero UIDs does not necessarily clear CAP_SETUID
    # and CAP_SETGID. Drop all three capability sets (also clears ambient).
    header = (ctypes.c_uint * 2)(0x20080522, 0)
    data = (ctypes.c_uint * 6)()
    _checked(_LIBC.capset(ctypes.byref(header), ctypes.byref(data)))
    _checked(_LIBC.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0))
    _checked(_LIBC.prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0))


def enter_peer(identity, channel):
    uid, gid, groups = identity
    # systemd may duplicate the accepted connection onto stdin and stdout.
    # The worker keeps only the private RPC channel. Helper execs inherit none.
    null = os.open(os.devnull, os.O_RDWR)
    for number in (0, 1, 2):
        os.dup2(null, number)
    for name in os.listdir("/proc/self/fd"):
        fd = int(name)
        if fd > 2 and fd != channel.fileno():
            try:
                os.close(fd)
            except OSError:
                pass
    os.chdir("/")
    os.umask(0o077)
    _checked(_LIBC.prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0))
    _checked(_LIBC.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0))
    if sorted(os.getgroups()) != sorted(groups):
        os.setgroups(groups)
    os.setresgid(gid, gid, gid)
    os.setresuid(uid, uid, uid)
    seal_credentials()
    os.environ.clear()
    os.environ.update(PATH="/usr/bin:/bin", HOME=pwd.getpwuid(uid).pw_dir,
                      XDG_RUNTIME_DIR=f"/run/user/{uid}", LC_ALL="C.UTF-8")


def limit_worker_network():
    # Qdrant lives on loopback inside the service's private network namespace.
    # The peer worker needs only Unix sockets, including its InferenceD socket.
    import errno
    seccomp = ctypes.CDLL("libseccomp.so.2")
    class Comparison(ctypes.Structure):
        _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_int),
                    ("value", ctypes.c_uint64), ("mask", ctypes.c_uint64)]
    seccomp.seccomp_init.argtypes = (ctypes.c_uint32,)
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_rule_add_array.argtypes = (
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint, ctypes.POINTER(Comparison))
    seccomp.seccomp_load.argtypes = (ctypes.c_void_p,)
    seccomp.seccomp_release.argtypes = (ctypes.c_void_p,)
    context = seccomp.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
    if not context:
        raise RuntimeError("Could not initialize worker network isolation.")
    try:
        reject = 0x00050000 | errno.EPERM  # SCMP_ACT_ERRNO
        unix_only = Comparison(0, 1, socket.AF_UNIX, 0)  # SCMP_CMP_NE
        for name, condition in ((b"socket", unix_only), (b"socketpair", unix_only),
                                (b"io_uring_setup", None)):
            number = seccomp.seccomp_syscall_resolve_name(name)
            if number < 0 or seccomp.seccomp_rule_add_array(
                    context, reject, number, int(condition is not None),
                    ctypes.byref(condition) if condition is not None else None) < 0:
                raise RuntimeError("Could not restrict worker network access.")
        if seccomp.seccomp_load(context) < 0:
            raise RuntimeError("Could not activate worker network isolation.")
    finally:
        seccomp.seccomp_release(context)
