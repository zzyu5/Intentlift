"""Prove register-staged guarded elementwise CUDA by concrete launch enumeration."""
import itertools, math, operator, re
from intentlift.core.errors import require
from ._cuda_ast import children, unwrap, assignment, qual_type, walk
INT={'int':(-(1<<31),1<<31),'unsigned int':(0,1<<32),'size_t':(0,1<<64),'unsigned long':(0,1<<64),'unsigned long long':(0,1<<64)}
OPS={'+':operator.add,'-':operator.sub,'*':operator.mul}
def capture(parsed,ctx,reg):
 f=parsed['function'];c=parsed['contract'];s=children(next(x for x in children(f) if x['kind']=='CompoundStmt'))
 def bare(x):
  if x['kind']=='AttributedStmt':
   z=children(x);require(len(z)==2 and z[0]['kind']=='LoopHintAttr','loop hint');return z[1]
  return x
 if len(s)<4 or any(x['kind']!='DeclStmt' for x in s[:-2]) or any(bare(x)['kind']!='ForStmt' for x in s[-2:]):return None
 a=c['parameters'];p=[x for x in children(f) if x['kind']=='ParmVarDecl']
 require(len(p)==len(a) and all(v['dtype']=='f32' and len(v['shape'])==1 and v['mode'] in {'input','output'} and v['name']==d['name'] and qual_type(d).replace('const ','')=='float *' for v,d in zip(a,p)),'staged ABI')
 out=[i for i,v in enumerate(a) if v['mode']=='output'];require(len(out)==1 and c['shared_mem']==0,'staged output')
 n=a[out[0]]['shape'][0];g=c['grid'];b=c['block'];require(0<n<=1048576 and len(g)==len(b)==3 and b[1:]==[1,1] and all(type(v)==int and 0<v<=1024 for v in g+b) and math.prod(g)*b[0]<=1048576,'staged launch')
 ptr={d['id']:(i,v) for i,(d,v) in enumerate(zip(p,a))}
 def ty(x):return x.get('type',{}).get('desugaredQualType',qual_type(x)).removeprefix('const ')
 def calc(x,e):
  k=x['kind'];t=ty(x)
  if k in {'ParenExpr','ConstantExpr','ImplicitCastExpr','CStyleCastExpr'}:
   require(len(children(x))==1 and (k in {'ParenExpr','ConstantExpr'} or x.get('castKind') in {'NoOp','LValueToRValue','IntegralCast'}),'integer conversion');v=calc(children(x)[0],e)
   if x.get('castKind')=='IntegralCast' and t in INT and INT[t][0]==0:v%=INT[t][1]
  elif k=='IntegerLiteral':v=int(x['value'])
  elif k=='DeclRefExpr':
   key=x['referencedDecl']['id'];require(key in e,'integer reference');v=e[key]
  elif k=='PseudoObjectExpr':
   names={z.get('referencedDecl',{}).get('name') for z in walk(x) if z['kind']=='DeclRefExpr'};axes={z.get('name') for z in walk(x) if z['kind']=='MemberExpr'}
   require(len(names)==len(axes)==1 and next(iter(names)) in {'blockIdx','threadIdx','blockDim','gridDim'} and next(iter(axes)) in {'__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'},'builtin coordinate');v=e[next(iter(names))]['xyz'.index(next(iter(axes))[-1])]
  else:
   require(k=='BinaryOperator' and x.get('opcode') in OPS and len(children(x))==2,'integer operator');l,r=[calc(z,e) for z in children(x)];v=OPS[x['opcode']](l,r)
  require(t in INT and INT[t][0]<=v<INT[t][1],'integer type or overflow');return v
 ds=[];regs={}
 for st in s[:-2]:
  z=children(st);require(len(z)==1 and z[0]['kind']=='VarDecl','declaration');d=z[0];t=ty(d)
  if t in INT:require(len(children(d))==1,'integer initializer');ds.append(d)
  else:
   m=re.fullmatch(r'float\s*\[\s*(\d+)\s*\]',t);require(m is not None and not children(d),'float register array: '+str(t));regs[d['id']]=int(m[1])
 require(1<=len(regs)<=8,'register count')
 def ref(x,key):
  x=unwrap(x);return x['kind']=='DeclRefExpr' and x['referencedDecl']['id']==key
 def loop(x,e):
  z=children(bare(x));require(len(z)==5 and z[1]=={} and z[0]['kind']=='DeclStmt' and len(children(z[0]))==1,'loop layout');d=children(z[0])[0];require(d['kind']=='VarDecl' and ty(d) in INT and len(children(d))==1,'iterator');co,step,bd=z[2:];require(co['kind']=='BinaryOperator' and co.get('opcode')=='<' and ref(children(co)[0],d['id']) and step['kind']=='UnaryOperator' and step.get('opcode')=='++' and ref(children(step)[0],d['id']) and bd['kind']=='CompoundStmt','loop induction');lo=calc(children(d)[0],e);hi=calc(children(co)[1],e);require(lo==0 and 0<hi<=1024,'loop bounds');return d['id'],hi,children(bd)
 def sub(x,e):
  x=unwrap(x);require(x['kind']=='ArraySubscriptExpr','member subscript');base,idx=children(x);base=unwrap(base);require(base['kind']=='DeclRefExpr','direct member base');return base['referencedDecl']['id'],calc(idx,e)
 def guard(x,e):
  require(x['kind']=='IfStmt' and len(children(x))==2,'guard no else');co,bd=children(x);co=unwrap(co);require(co['kind']=='BinaryOperator' and co.get('opcode')=='<' and bd['kind'] in {'CompoundStmt','BinaryOperator'},'exclusive guard');return calc(children(co)[0],e)<calc(children(co)[1],e),(children(bd) if bd['kind']=='CompoundStmt' else [bd])
 samples=[];expr=None
 for coord in itertools.product(*(range(x) for x in g)):
  for lane in range(b[0]):
   e={'blockIdx':coord,'threadIdx':(lane,0,0),'blockDim':tuple(b),'gridDim':tuple(g)}
   for d in ds:e[d['id']]=calc(children(d)[0],e)
   li,lim,lb=loop(s[-2],e);wi,wlim,wb=loop(s[-1],e);require(lim==wlim and len(lb)==len(wb)==2 and lb[0]['kind']==wb[0]['kind']=='DeclStmt' and lb[1]['kind']==wb[1]['kind']=='IfStmt','paired loop bodies')
   storage={r:{} for r in regs}
   def visit(body,iv,i):
    e[iv]=i;d=children(body[0]);require(len(d)==1 and d[0]['kind']=='VarDecl' and ty(d[0]) in INT and len(children(d[0]))==1,'loop local');e[d[0]['id']]=calc(children(d[0])[0],e);return guard(body[1],e)
   for i in range(lim):
    active,items=visit(lb,li,i)
    if active:
     for item in items:
      dst,val=assignment(item);r,j=sub(dst,e);require(r in regs and 0<=j<regs[r] and j not in storage[r],'register single load');p,k=sub(val,e);require(p in ptr and ptr[p][1]['mode']=='input' and 0<=k<ptr[p][1]['shape'][0],'load in view');storage[r][j]=(ptr[p][0],k)
   for i in range(wlim):
    active,items=visit(wb,wi,i)
    if not active:continue
    require(len(items)==1,'single guarded store');dst,val=assignment(items[0]);p,k=sub(dst,e);require(p in ptr and ptr[p][0]==out[0] and 0<=k<n,'store in view')
    def value(x):
     x=unwrap(x);require(qual_type(x) in {'float','const float'},'f32 expression')
     if x['kind']=='ArraySubscriptExpr':
      r,j=sub(x,e);require(r in storage and j in storage[r],'initialized register');slot,index=storage[r][j];require(index==k,'same-coordinate staged load');return {'op':'read','slot':slot,'axes':(0,)}
     require(x['kind']=='BinaryOperator' and x.get('opcode') in reg.binary and len(children(x))==2,'binary expression');rule=reg.binary[x['opcode']];require(rule['spelling']==x['opcode'],'operator spelling');return {'op':rule['intent'],'spelling':rule['spelling'],'args':[value(z) for z in children(x)]}
    cur=value(val)
    if expr is None:expr=cur
    require(cur==expr,'consistent expression');samples.append(k)
 require(len(samples)==n and sorted(samples)==list(range(n)),'exact output coverage')
 return {'parameters':a,'shape':(n,),'store':out[0],'expression':expr}
def register(registry):pass
