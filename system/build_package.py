"""Build the offline amd64 runtime shared by the Sapho and Ridulian installers."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sysconfig
import tempfile

SYSTEM = Path(__file__).resolve().parent
ROOT = SYSTEM.parent
ENGINE = ROOT / 'semantic_engine'
QDRANT_SHA256 = '8019db3c315d27fe663d639a6cdc6f60dff2ae903312daea492b159b553ad66f'
HARRIER_SHA256 = 'def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a'


def verify_asset(path: Path, digest: str):
    with path.open('rb') as source:
        if hashlib.file_digest(source, 'sha256').hexdigest() != digest:
            raise ValueError(f'Expected the pinned release asset for {path.name}.')


def build_runtime(dest: Path, qdrant: Path, site_packages: Path):
    """Stage relocatable engine, local tokenizer and native Qdrant 1.16.3."""
    harrier = ROOT / '.runtime/models/harrier-0.6b/tokenizer.json'
    verify_asset(qdrant, QDRANT_SHA256)
    verify_asset(harrier, HARRIER_SHA256)
    dest.mkdir(parents=True, exist_ok=True)
    package = dest / 'semantic_engine'
    package.mkdir()
    for item in ENGINE.glob('*.py'):
        shutil.copyfile(item, package / item.name)
    vendor = dest / 'vendor'
    vendor.mkdir()
    for name in ('inference_client', 'tokenizers'):
        shutil.copytree(site_packages / name, vendor / name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        metadata, = site_packages.glob(name + '-*.dist-info')
        shutil.copytree(metadata, vendor / metadata.name, ignore=shutil.ignore_patterns('direct_url.json', 'RECORD', 'INSTALLER', 'REQUESTED'))
    tokenizer = dest / '.runtime/models/harrier-0.6b'
    tokenizer.mkdir(parents=True)
    shutil.copyfile(harrier, tokenizer / 'tokenizer.json')
    native = dest / '.runtime/bin/qdrant'
    native.parent.mkdir()
    shutil.copyfile(qdrant, native)
    native.chmod(0o755)
    licenses = dest / 'licenses'
    licenses.mkdir()
    for name in ('QDRANT-LICENSE', 'HARRIER-LICENSE', 'THIRD_PARTY'):
        shutil.copyfile(SYSTEM / name, licenses / name)
    launcher = dest / 'semantic-engine'
    shutil.copyfile(SYSTEM / 'semantic-engine', launcher)
    launcher.chmod(0o755)
    return dest


def build_deb(output, qdrant, site_packages):
    with tempfile.TemporaryDirectory(prefix='ridulian-package-') as tmp:
        pkg = Path(tmp) / 'root'
        lib = build_runtime(pkg / 'usr/lib/ridulian-index', qdrant, site_packages)
        for name in ('directory-service', 'system_qdrant.py', 'configure_storage.py'):
            shutil.copy2(SYSTEM / name, lib / name)
        package_files = {
            'usr/lib/systemd/system': ('ridulian-index.socket', 'ridulian-index@.service', 'ridulian-qdrant.service'),
            'DEBIAN': ('control', 'postinst', 'prerm', 'postrm', 'conffiles', 'templates', 'config'),
            'etc/ridulian': ('index.ini',),
        }
        for folder, names in package_files.items():
            destination = pkg / folder
            destination.mkdir(parents=True, exist_ok=True)
            for name in names:
                shutil.copy2(SYSTEM / name, destination / name)
        # Build umask must not affect the installed interpreter, modules or native assets.
        pkg.chmod(0o755)
        for entry in pkg.rglob('*'):
            entry.chmod(0o755 if entry.is_dir() or entry.stat().st_mode & 0o111 else 0o644)
        output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['dpkg-deb', '--root-owner-group', '-Zgzip', '-z4', '--build', pkg, output], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'dist/ridulian-index_0.3.1_amd64.deb')
    parser.add_argument('--qdrant', type=Path, default=ROOT / '.runtime/bin/qdrant')
    parser.add_argument('--site-packages', type=Path, default=Path(sysconfig.get_path('platlib')))
    args = parser.parse_args()
    build_deb(args.output, args.qdrant, args.site_packages)
