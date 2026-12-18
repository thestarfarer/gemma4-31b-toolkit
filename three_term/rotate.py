"""Keep a verified copy on the host while the next checkpoint uses the disk."""
import hashlib,os,sys,subprocess,time,shutil,fcntl
from pathlib import Path
CHUNK=16*1024**2
def hold(path):
    fd=os.memfd_create('coscomp-'+path.name,os.MFD_CLOEXEC|os.MFD_ALLOW_SEALING)
    link=Path(f"/proc/{os.getpid()}/fd/{fd}")
    original=hashlib.sha256()
    with path.open('rb') as src,open(fd,'wb',closefd=False) as dest:
        while buf:=src.read(CHUNK):
            original.update(buf)
            dest.write(buf)
    fcntl.fcntl(fd,fcntl.F_ADD_SEALS,fcntl.F_SEAL_WRITE|fcntl.F_SEAL_SHRINK|fcntl.F_SEAL_GROW|fcntl.F_SEAL_SEAL)
    with link.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').digest()==original.digest()
    assert link.stat().st_size==path.stat().st_size
    tmp=path.with_suffix('.ramlink')
    tmp.symlink_to(link)
    os.replace(tmp,path)
    print("READY",flush=True)
    sys.stdout.close()
    while path.is_symlink() and path.readlink()==link:
        time.sleep(3)
    os.close(fd)
def reserve(directory,need):
    root=Path(directory).resolve()
    root.mkdir(exist_ok=True,parents=True)
    def enough():return shutil.disk_usage(root).free>=need
    if enough():return
    complete=sorted([p for p in root.glob('checkpoint-*') if p.name[11:].isdigit() and (p/'complete.json').is_file()],key=lambda p:int(p.name[11:]))
    if not complete: raise RuntimeError(f"No room for {need} bytes at {root}")
    checkpoint=complete[-1]
    for path in sorted((checkpoint/'dcp').glob('*.distcp')):
        if path.is_symlink():
            assert path.is_file()
            continue
        if enough():break
        print('Staging old checkpoint shard in verified RAM until replacement:',path,flush=True)
        with open(root/'stage.log','a') as log:
            keeper=subprocess.Popen([sys.executable,__file__,str(path)],stdout=subprocess.PIPE,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True,text=True,close_fds=True)
            if keeper.stdout.readline().strip()!='READY' or not path.is_file():raise RuntimeError('Could not stage '+str(path))
    for attempt in range(90):
        if enough():return
        time.sleep(1)
    if not enough():raise RuntimeError('Disk space still low')
if __name__=='__main__':hold(Path(sys.argv[1]))
