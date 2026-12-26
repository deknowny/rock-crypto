import pathlib,platform,re,shutil,subprocess,sys,os
def sh(c,**k): return subprocess.run(c,shell=True,capture_output=True,text=True,**k)
MAC=platform.system()=="Darwin"; X86=platform.machine()=="x86_64"
if MAC: info=""; print("CPU",sh("sysctl -n machdep.cpu.brand_string").stdout.strip())
else:
    info=pathlib.Path("/proc/cpuinfo").read_text()
    print("CPU",(re.search(r"model name\s*: (.*)",info) or re.search(r"CPU part\s*: (.*)",info))[1],[f for f in ("bmi2","adx","avx512f","avx512ifma","avx512vl") if f in info],flush=True)
FILES=["src/bignum/mod.rs","src/bignum/blocks.rs","src/bignum/blocks/x86_64.rs","src/bignum/blocks/aarch64.rs","src/cpu.rs"]
SRC={f:pathlib.Path(f).read_text() for f in FILES}
def one(s,a,b,n=1):
    assert s.count(a)==n,(s.count(a),a); return s.replace(a,b)

B={}; ARG=""; ROUNDS=5
def build(name,edit=None,root=".",flags=""):
    t=dict(SRC)
    if edit: edit(t)
    if root==".":
        for f,s in t.items(): pathlib.Path(f).write_text(s)
    else: shutil.copy("examples/lab_pow.rs",root+"/examples/lab_pow.rs")
    o=sh("cargo build --release --example lab_pow",cwd=root,env=os.environ|{"RUSTFLAGS":flags})
    for f,s in SRC.items(): pathlib.Path(f).write_text(s)
    if o.returncode or "warning: unused" in o.stderr: print("BUILD",name,o.returncode,o.stderr[-5000:],flush=True)
    if o.returncode: return
    b=pathlib.Path("target")/f"lab-{len(B)}"; b.parent.mkdir(exist_ok=True)
    shutil.copy(f"{root}/target/release/examples/lab_pow",b); B[name]=b
DUMP=[]
def step(name,c,**env):
    o=sh(c,env={**os.environ,**env}); print("STEP",name,o.returncode,flush=True)
    if o.returncode: print(o.stdout[-2500:],o.stderr[-4000:])
    return o

FILES+=["src/bignum/ifma.rs","src/bignum/avx2.rs","src/bignum/blocks/adx.rs"] if X86 else ["src/bignum/blocks/aarch64_wide.rs"]
SRC={f:pathlib.Path(f).read_text() for f in FILES}
def noifma(t): t["src/cpu.rs"]=one(t["src/cpu.rs"],"pub(crate) fn ifma() -> bool {\n    if HIDE_AVX512 {","pub(crate) fn ifma() -> bool {\n    if true {")
sh("git clone -q --depth 1 https://github.com/deknowny/rock-crypto target/main")
build("main",root="target/main"); build("new")
if X86 and "avx512ifma" in info: build("avx2",noifma)
def branches(key):
    out=sh(f"objdump -d --no-show-raw-insn {'' if MAC else '-C'} {B[key]}").stdout; cur=None; L=[]
    for l in out.splitlines()+["0 <end>:"]:
        if m:=re.match(r"^[0-9a-f]+ <(.*)>:$",l):
            if cur and re.search("bignum",cur) and re.search("ifma|avx2|pow|blocks|lookup|mont",cur):
                print("\nX CODE",cur[-90:],len(L),"instructions")
                for i,t in enumerate(L):
                    if re.match(r"j(?!mp)|b\.|cbn?z|tbn?z|cmov|csel|div|udiv",t): print("X    ",re.sub(r"\s*<.*","",t).ljust(26),"after:"," ; ".join(re.sub(r"\s*[<#].*","",x) for x in L[max(0,i-2):i]))
            cur,L=m[1],[]
        elif m:=re.match(r"^\s*[0-9a-f]+:\s*(\S.*)$",l): L.append(re.sub(r"\s+"," ",m[1]))
branches("new")

best={}
def go(key,cmd):
    o=sh(cmd)
    if o.returncode: print("RUN",key,o.stderr[-500:])
    for l in o.stdout.splitlines():
        if l[0]=="#":
            if key not in best: print(l); best[key]=1
            continue
        c,n,ns=l.split(","); d=best.setdefault((c,int(n)),{}); v=float(ns); d[key]=min(d.get(key,v),v)
first=next(iter(B.values()))
for _ in range(ROUNDS):
    for k,b in B.items(): go(k,f"{b} {ARG}")
    go("openssl",f"{first} openssl")
best={k:v for k,v in best.items() if isinstance(k,tuple)}
cols=["openssl"]+list(B)
print("\n| ns | "+" | ".join(cols)+" |")
for (c,n),d in sorted(best.items()): print(f"| {c} {n} | "+" | ".join("%.1f"%d[k] if k in d else "-" for k in cols)+" |")
def loops(key,fn):
    out=sh(f"objdump -d --no-show-raw-insn {'' if MAC else '-C'} {B[key]}").stdout; cur=None; L=[]
    for l in out.splitlines()+["0 <end>:"]:
        if m:=re.match(r"^[0-9a-f]+ <(.*)>:$",l):
            if cur and re.search(fn,cur): yield cur,L
            cur,L=m[1],[]
        elif m:=re.match(r"^\s*([0-9a-f]+):\s*(\S.*)$",l): L.append((int(m[1],16),m[2]))
def body(L):
    bigs=[]
    for i,(a,t) in enumerate(L):
        if m:=re.match(r"(?:j\w+|b\.\w+|cbn?z\s+\w+,|b)\s+(?:0x)?([0-9a-f]+)\b",t):
            to=int(m[1],16); k=[x for x,(b,_) in enumerate(L) if b==to]
            if k and k[0]<i: bigs.append((i-k[0],k[0],i))
    return [t for _,t in L[max(bigs)[1]:max(bigs)[2]+1]] if bigs else []
for key,fn,show in DUMP:
    if key not in B: continue
    for name,L in loops(key,fn):
        b=body(L); sp=[t for t in b if re.search(r"\(%rsp\)|\(%rbp\)|\[sp",t)]
        frame=[t for _,t in L[:30] if re.search(r"sub\s+\$?.*(rsp|sp)",t)]
        print("\nLOOP",key,name[-70:],len(b),"instructions,",len(sp),"with the stack, frame",frame)
        if show: print("\n".join("    "+re.sub(r"\s*(<.*|#.*)$","",t) for t in b))
