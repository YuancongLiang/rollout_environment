"""Root-owned boot helper for the dedicated, non-login Banking launcher.

NFS source permissions stay unchanged. Bind only the required source roots to
private local aliases, then bwrap selects the individual assets for each worker.
This helper is installed root:root 0700, and never executes model commands.
"""
import argparse
import ctypes
import os
from pathlib import Path
import pwd
import subprocess


def access_acl(path, text):
    lib = ctypes.CDLL("libacl.so.1", use_errno=True)
    lib.acl_from_text.argtypes = [ctypes.c_char_p]
    lib.acl_from_text.restype = ctypes.c_void_p
    lib.acl_set_file.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p]
    lib.acl_set_file.restype = ctypes.c_int
    lib.acl_free.argtypes = [ctypes.c_void_p]
    acl = lib.acl_from_text(text.encode())
    if not acl:
        raise OSError(ctypes.get_errno(), "acl_from_text")
    try:
        if lib.acl_set_file(os.fsencode(path), 0x8000, acl):
            raise OSError(ctypes.get_errno(), "acl_set_file", str(path))
    finally:
        lib.acl_free(acl)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--verifier", required=True)
    parser.add_argument("--unmount", action="store_true")
    args = parser.parse_args()
    if os.geteuid() != 0:
        raise SystemExit("must run as administrator")
    uid = pwd.getpwnam("milu-rollout").pw_uid
    if not uid:
        raise SystemExit("launcher account must not be root")
    root = Path("/run/milu-rollout")
    if root.is_symlink():
        raise SystemExit("refusing symlink runtime root")
    sources = [(Path(args.project).resolve(), root / "project"),
               (Path(args.verifier).resolve(), root / "verifier")]
    if args.unmount:
        for source, target in reversed(sources):
            if os.path.ismount(target):
                if not os.path.samestat(source.stat(), target.stat()):
                    raise SystemExit("unexpected mount source: " + str(target))
                subprocess.run(["/usr/bin/umount", str(target)], check=True)
        return
    if "milu-rollout-bwrap (unconfined)" not in Path("/sys/kernel/security/apparmor/profiles").read_text():
        raise SystemExit("dedicated AppArmor profile is not loaded")
    for path, permission in [(Path("/usr/local/libexec/milu-rollout"), "--x"),
                             (Path("/usr/local/libexec/milu-rollout/bwrap"), "r-x")]:
        if path.is_symlink() or path.stat().st_uid != 0:
            raise SystemExit("launcher must be administrator-owned: " + str(path))
        access_acl(path, f"user::rwx\nuser:{uid}:{permission}\ngroup::r-x\nmask::r-x\nother::---\n")
    root.mkdir(mode=0o700, exist_ok=True)
    os.chown(root, 0, 0)
    access_acl(root, f"user::rwx\nuser:{uid}:--x\ngroup::---\nmask::--x\nother::---\n")
    for source, target in sources:
        if target.is_symlink() or not source.is_dir():
            raise SystemExit("invalid source or target: " + str(target))
        target.mkdir(mode=0o755, exist_ok=True)
        if os.path.ismount(target):
            if not os.path.samestat(source.stat(), target.stat()):
                raise SystemExit("unexpected mount source: " + str(target))
        else:
            subprocess.run(["/usr/bin/mount", "--bind", str(source), str(target)], check=True)
        subprocess.run(["/usr/bin/mount", "--make-private", str(target)], check=True)
        subprocess.run(["/usr/bin/mount", "-o", "remount,bind,ro,nosuid,nodev", str(target)], check=True)


if __name__ == "__main__":
    main()
