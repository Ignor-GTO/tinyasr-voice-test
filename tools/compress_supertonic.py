"""Сжатие Supertonic 3 для страницы: веса хранятся в int8 (по каналам) или float16, вычисления остаются во float32.
Исходники: onnx/vector_estimator.onnx и onnx/vocoder.onnx из supertonic-3 (OpenRAIL-M, Supertone Inc.).
Самые чувствительные слои (SENS) остаются во float16: они дают больше половины всей ошибки."""
import onnx, numpy as np
from onnx import numpy_helper as nh,helper as h,TensorProto as T
def q(src,dst,skip=(),only=None):
    sizes=[]
    m=onnx.load(src); g=m.graph; pass
    init={i.name:i for i in g.initializer}; use={}
    for n in g.node:
        for k,i in enumerate(n.input):
            if i in init: use.setdefault(i,[]).append((n,k))
    new=[];cnt=0
    for name,us in use.items():
        t=init[name]
        if t.data_type!=T.FLOAT or np.prod(t.dims)<4096: continue
        n,k=us[0]
        if len({(u.op_type,j) for u,j in us})>1: continue
        a=nh.to_array(t)
        if n.op_type=="Conv" and k==1: ax=0
        elif n.op_type=="MatMul" and a.ndim==2: ax=1 if k==1 else 0
        elif n.op_type=="Gemm" and k==1: ax=0
        elif n.op_type=="Gather" and k==0: ax=0
        else: continue
        sizes.append(name)
        if skip=="all" or name in skip:
            g.initializer.remove(t); g.initializer.append(nh.from_array(a.astype(np.float16),name+"_f16")); new.append(h.make_node("Cast",[name+"_f16"],[name],name=name+"_c",to=T.FLOAT)); continue
        if only is not None and name!=only: continue
        s=np.abs(a).max(axis=tuple(i for i in range(a.ndim) if i!=ax),keepdims=True)/127; s[s==0]=1
        w=np.clip(np.rint(a/s),-127,127).astype(np.int8); g.initializer.remove(t)
        g.initializer.extend([nh.from_array(w,name+"_q8"),nh.from_array(s.reshape(-1).astype(np.float32),name+"_s")])
        new.append(h.make_node("DequantizeLinear",[name+"_q8",name+"_s"],[name],name=name+"_dq",axis=ax)); cnt+=1
    ns=list(g.node); del g.node[:]; g.node.extend(new+ns); p=m.metadata_props.add(); p.key="modified"; p.value="weights stored as int8 per output channel; activations fp32"
    if m.opset_import[0].version<13: print("OPSET<13!")
    onnx.save(m,dst);  return sizes

SENS = ['onnx::MatMul_3407', 'onnx::MatMul_3452', 'onnx::MatMul_3497', 'onnx::MatMul_3542', 'onnx::MatMul_3543', 'vector_estimator.tts.ttl.vector_field.main_blocks.22.convnext.0.pwconv2.weight', 'vector_estimator.tts.ttl.vector_field.proj_in.net.weight', 'vector_estimator.tts.ttl.vector_field.proj_out.net.weight']
if __name__ == '__main__':
    q('vocoder.onnx', 'tts-vocoder-f16.onnx', skip='all')
    q('vector_estimator.onnx', 'tts-vector-w8.onnx', skip=SENS)
