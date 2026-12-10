"""Checked integer member analysis and streaming affine-prefix emission.

The source SIMT interpreter supplies values, addresses and protocol traces. The
emitter only consumes proved affine member expressions; it has no CUDA pattern
or source-helper-name recognition.
"""
from . import _integer_simt as M
from ._cuda_ast import children, walk
from .simt_members import need
from ._dsl_emit import parallel_headers


def capture_integer(parsed):
    c=parsed['contract']; abi=c['parameters']; fn=parsed['function']; ps=[p for p in children(fn) if p.get('kind')=='ParmVarDecl']
    if not abi or len(abi)!=len(ps): return None
    if not all(a['dtype']=='i32' and a['mode'] in {'input','output','inout'} and M.typ(p)=='int *' and len(a['shape'])==1 and type(a['shape'][0])is int and a['shape'][0]>0 for a,p in zip(abi,ps)): return None
    if not any(a['mode']=='inout' for a in abi): return None
    need(c['grid'][1:]==c['block'][1:]==[1,1] and 0<c['block'][0]<=1024 and 0<c['grid'][0]<=16,'integer launch analysis bound')
    body=next((z for z in children(fn) if z.get('kind')=='CompoundStmt'),None)
    need(body is not None,'integer entry body missing')
    nodes=[body]+[z for f in parsed.get('device_functions',{}).values() for z in children(f) if z.get('kind')=='CompoundStmt']
    need(not any(z.get('kind')=='DeclRefExpr' and z.get('referencedDecl',{}).get('name')=='blockIdx' for b in nodes for z in walk(b)),'integer protocol depends on physical block identity')
    memory={}; blocks=[]; all_access=set()
    for p in range(c['grid'][0]):
        it=M.Machine(parsed,abi,ps,memory); it.logical=p
        it.statement(body,list(range(c['block'][0])))
        blocks.append(it); memory=it.global_memory
        all_access.update(it.normal_reads); all_access.update(it.normal_writes)
    # Allocation is the only cross-owner read/modify/write dependency permitted.
    need(all(len(it.adds)==1 for it in blocks),'one atomic allocation per workgroup required')
    counter=blocks[0].adds[0][0]
    need(abi[counter[0]]['mode']=='inout' and abi[counter[0]].get('input_range')==[0,0] and abi[counter[0]]['shape']==[1] and counter[1]==0,'allocation initial state or extent')
    for p,it in enumerate(blocks):
        need(it.adds==[(counter,p,p+1)],'atomic allocation is not a unique monotone numbering',partition=p)
        need([z for z in it.trace if z[0]=='write' and z[1]==counter]==[('write',counter,p+1)],'extra writes to allocation counter')
    owners={}; pubs={}
    for p,it in enumerate(blocks):
        for op,key,v in it.trace:
            if op!='write' or key==counter: continue
            need(key not in owners or owners[key]==p,'communication has multiple workgroup writers',address=key)
            owners[key]=p
            if key not in pubs:
                a=abi[key[0]]; r=a.get('input_range')
                need(a['mode']=='inout' and r is not None and r[0]==r[1],'publication initial state not declared',slot=key[0])
                pubs[key]=[r[0]]
            if v not in pubs[key]: pubs[key].append(v)
    need(counter not in all_access and not(all_access&set(owners)),'communication aliases normal data accesses')
    for p,it in enumerate(blocks):
        for q,other in enumerate(blocks):
            if p==q: continue
            need(not(set(it.normal_writes)&(other.normal_reads|set(other.normal_writes))),'normal data crosses workgroup ownership',writer=p,other=q)
        for op,key,v in it.trace:
            if op=='read': need(key in owners and owners[key]<p,'publication dependency must point to a prior logical owner',reader=p,address=key)
    # Re-execute source with every publication-state alternative. A successful
    # loop proof is an overapproximation of all possible atomic completion
    # orders. In particular it includes independently mixed old/new snapshots.
    memory={}; proofs=[]
    for p,baseline in enumerate(blocks):
        available={k:tuple(v) for k,v in pubs.items() if owners[k]<p}
        it=M.Machine(parsed,abi,ps,memory,available); it.logical=p
        it.statement(body,list(range(c['block'][0])))
        need(it.normal_writes==baseline.normal_writes and it.global_memory==baseline.global_memory and it.adds==baseline.adds,'publication analysis changed completed member values',partition=p)
        need([z for z in it.trace if z[0]=='write']==[z for z in baseline.trace if z[0]=='write'],'publication analysis changed state transitions',partition=p)
        for op,key,v in it.trace:
            if op=='read': need(key in owners and owners[key]<p,'alternate publication dependency is not backward',reader=p,address=key)
        proofs.extend(it.poll_proofs); memory=it.global_memory
    final={}
    for it in blocks: final.update(it.normal_writes)
    for k in owners: final[k]=memory[k]
    final[counter]=memory[counter]
    for s,a in enumerate(abi):
        if a['mode'] in {'output','inout'}:
            need(sorted(i for slot,i in final if slot==s)==list(range(a['shape'][0])),'integer observable domain is not exactly covered',slot=s)
    return streaming(abi,final,counter[0],proofs)


def streaming(abi,final,owner,proofs):
    # Value-level compression: certify a whole output view is an affine map of
    # successively longer prefixes of one input. Every scalar member is checked.
    candidates=[]; mismatch=[]
    for s,a in enumerate(abi):
        n=a['shape'][0]
        if n<=1 or a['mode'] not in {'output','inout'}: continue
        values=[M.linear(final[s,j]) for j in range(n)]
        for delta in (0,1):
            exemplar=next((v for v in values if v.terms),None)
            if exemplar is None or len(exemplar.terms)!=1: continue
            src,begin,end,coefficient=exemplar.terms[0]; const=exemplar.const
            if begin!=0 or abi[src]['shape']!=a['shape']: continue
            expected=[M.Linear(((src,0,j+delta,coefficient),) if j+delta else (),const) for j in range(n)]
            if values==expected:
                candidates.append((s,src,delta,coefficient,const))
            else:
                j=next(j for j in range(n) if values[j]!=expected[j]); mismatch.append({'slot':s,'delta':delta,'index':j,'actual':str(values[j]),'expected':str(expected[j])})
    need(len(candidates)==1,'affine streaming member map not proved',candidates=len(candidates),mismatch=mismatch)
    dst,src,delta,coefficient,const=candidates[0]; n=abi[dst]['shape'][0]
    need(abi[src]['mode'] in {'input','inout'} and (src==dst or abi[src]['mode']=='input'),'streaming source may be overwritten by another output')
    # Only source leaves from this same stream are allowed. Other observable
    # results may be affine prefix snapshots, including packed state words.
    extras=[]
    for (s,j),value in sorted(final.items()):
        if s==dst: continue
        v=M.linear(value)
        if not v.terms: extras.append((s,j,0,0,v.const)); continue
        need(len(v.terms)==1,'streaming side result is not a single affine interval',slot=s)
        r,start,end,c=v.terms[0]
        need(r==src and start==0 and 0<end<=n,'streaming side result prefix coverage',slot=s,start=start,end=end)
        extras.append((s,j,end,c,v.const))
    need(abi[owner]['shape']==[1] and owner!=src and owner!=dst,'streaming unique owner view')
    # Signed ABI leaves must equal the unsigned symbolic leaves numerically.
    r=abi[src].get('input_range')
    need(r and 0<=r[0]<=r[1] and n*r[1]<(1<<31),'streaming signed accumulator range')
    return {'parameters':abi,'shape':tuple(abi[dst]['shape']),'store':dst,
            'expression':{'op':'integer_stream','source':src,'owner':owner,'delta':delta,'coefficient':coefficient,'constant':const,'extras':extras,'proofs':proofs}}


def emit(program,context,registry):
    abi=program['parameters']; e=program['expression']; dst=program['store']; src=e['source']; owner=e['owner']; n=abi[dst]['shape'][0]
    dirs={'input':'In','output':'Out','inout':'InOut'}
    anns=', '.join(f"arg{s}: I.{dirs[a['mode']]}[I.i32, {tuple(a['shape'])}]" for s,a in enumerate(abi))
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({anns}):',*parallel_headers(f'arg{owner}',('owner',)), '        acc = I.i32(0)']
    ends=sorted({end for s,j,end,c,k in e['extras'] if end})
    for end in ends: lines.append(f'        prefix{end} = I.i32(0)')
    lines.extend([f'        for index in I.ordered({n}):',f'            original = arg{src}[index]','            next_acc = acc + original'])
    value='acc' if e['delta']==0 else 'next_acc'
    def affine(v,c,k):
        if c!=1: v=f'({v} * I.i32({c}))'
        if k: v=f'({v} + I.i32({k}))'
        return v
    lines.append(f"            arg{dst}[index] = {affine(value,e['coefficient'],e['constant'])}")
    for end in ends: lines.append(f'            prefix{end} = next_acc if index + 1 == {end} else prefix{end}')
    lines.append('            acc = next_acc')
    for s,j,end,c,k in e['extras']:
        value=affine(f'prefix{end}',c,k) if end else f'I.i32({(k+(1<<31))%(1<<32)-(1<<31)})'
        lines.append(f'        arg{s}[{j}] = {value}')
    return '\n'.join(lines)+'\n'


def register(registry):
    pass
