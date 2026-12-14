import subprocess, statistics, torch
M=K=4096; GROUP=32; dev='cuda'; torch.manual_seed(0)
w_int=torch.randint(-8,8,(M,K),device=dev)
packed=((w_int[:,0::2]+8)|((w_int[:,1::2]+8)<<4)).to(torch.uint8)
pw=packed.view(torch.int32)
scales=(torch.rand(M,K//GROUP,device=dev)*0.02+0.005).float()
x=torch.randn(K,device=dev); wb=packed.numel()+scales.numel()*4
ref=(w_int.double()*scales.double().repeat_interleave(GROUP,dim=1)@x.double()).float()
cu=r'''
#include <cuda_runtime.h>
#include <cstdint>
__global__ void quant_x(const float* x, int32_t* qxe, int32_t* qxo, float* sx, int32_t* sumq){
    int g=threadIdx.x; if(g>=128) return;
    float mx=0; for(int i=0;i<32;i++) mx=fmaxf(mx,fabsf(x[g*32+i]));
    float s=mx/127.0f; if(s==0)s=1; sx[g]=s; int sum=0;
    for(int w=0;w<4;w++){int32_t ew=0,ow=0;
      for(int b=0;b<4;b++){int i=w*8+b*2;
        int q=max(-127,min(127,(int)lrintf(x[g*32+i]/s))); sum+=q; ew|=(q&0xFF)<<(b*8);
        int q2=max(-127,min(127,(int)lrintf(x[g*32+i+1]/s))); sum+=q2; ow|=(q2&0xFF)<<(b*8);}
      qxe[g*4+w]=ew; qxo[g*4+w]=ow;}
    sumq[g]=sum;
}
template<int R>
__global__ void dp4a_rows(const uint4* __restrict__ pw, const float* __restrict__ scales,
  const int32_t* __restrict__ qxe,const int32_t* __restrict__ qxo,
  const float* __restrict__ sx,const int32_t* __restrict__ sumq,float* __restrict__ y){
  int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
  int row0=warp*R; if(row0>=4096) return;
  // lane owns groups lane, lane+32, lane+64, lane+96
  float acc[R]={0};
  #pragma unroll
  for(int gg=0;gg<4;gg++){ int g=lane+gg*32;
    int32_t qe[4],qo[4];
    #pragma unroll
    for(int w=0;w<4;w++){qe[w]=qxe[g*4+w];qo[w]=qxo[g*4+w];}
    float s=sx[g]; int32_t sq=sumq[g];
    #pragma unroll
    for(int r=0;r<R;r++){ int row=row0+r;
      uint4 v=pw[row*128+g]; uint32_t words[4]={v.x,v.y,v.z,v.w};
      int32_t sumi=0;
      #pragma unroll
      for(int w=0;w<4;w++){ sumi=__dp4a((int)(words[w]&0x0F0F0F0Fu),qe[w],sumi);
                            sumi=__dp4a((int)((words[w]>>4)&0x0F0F0F0Fu),qo[w],sumi); }
      sumi-=8*sq;
      acc[r]+=(float)sumi*scales[row*128+g]*s;
    }
  }
  #pragma unroll
  for(int r=0;r<R;r++){ float a=acc[r];
    #pragma unroll
    for(int o=16;o>0;o>>=1)a+=__shfl_down_sync(0xffffffff,a,o);
    if(lane==0)y[row0+r]=a; }
}
extern "C" void launch(const void* pw,const float* s,const float* x,float* y,
  int32_t* qxe,int32_t* qxo,float* sx,int32_t* sumq,int quant,int R){
  if(quant) quant_x<<<1,128>>>(x,qxe,qxo,sx,sumq);
  int warps=4096/R;
  if(R==1)dp4a_rows<1><<<(warps+7)/8,256>>>((const uint4*)pw,s,qxe,qxo,sx,sumq,y);
  if(R==2)dp4a_rows<2><<<(warps+7)/8,256>>>((const uint4*)pw,s,qxe,qxo,sx,sumq,y);
  if(R==4)dp4a_rows<4><<<(warps+7)/8,256>>>((const uint4*)pw,s,qxe,qxo,sx,sumq,y);
  if(R==8)dp4a_rows<8><<<(warps+7)/8,256>>>((const uint4*)pw,s,qxe,qxo,sx,sumq,y);
  if(R==16)dp4a_rows<16><<<(warps+7)/8,256>>>((const uint4*)pw,s,qxe,qxo,sx,sumq,y);
}
'''
open('/tmp/dp4a2.cu','w').write(cu)
r=subprocess.run(['nvcc','-O3','-arch=sm_75','-shared','-Xcompiler','-fPIC','/tmp/dp4a2.cu','-o','/tmp/dp4a2.so'],capture_output=True,text=True)
print('nvcc',r.returncode,r.stderr[-200:],flush=True)
import ctypes; lib=ctypes.CDLL('/tmp/dp4a2.so')
qxe=torch.empty(512,device=dev,dtype=torch.int32);qxo=torch.empty_like(qxe)
sx=torch.empty(128,device=dev);sumq=torch.empty(128,device=dev,dtype=torch.int32)
y=torch.empty(M,device=dev)
def run(quant,R):
    lib.launch(ctypes.c_void_p(pw.data_ptr()),ctypes.c_void_p(scales.data_ptr()),ctypes.c_void_p(x.data_ptr()),
      ctypes.c_void_p(y.data_ptr()),ctypes.c_void_p(qxe.data_ptr()),ctypes.c_void_p(qxo.data_ptr()),
      ctypes.c_void_p(sx.data_ptr()),ctypes.c_void_p(sumq.data_ptr()),quant,R)
def bench(fn):
    for _ in range(20):fn()
    torch.cuda.synchronize();ts=[]
    for _ in range(5):
        a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(200):fn()
        b.record();torch.cuda.synchronize();ts.append(a.elapsed_time(b)/200*1000)
    return statistics.median(ts)
for R in [1,2,4,8,16]:
    run(1,R);torch.cuda.synchronize()
    err=(y-ref).abs().max().item()
    us=bench(lambda:run(1,R));us2=bench(lambda:run(0,R))
    print(f'R={R} +quant {us:.1f}us {wb/us/1e3:.1f}GB/s  noquant {us2:.1f}us {wb/us2/1e3:.1f}GB/s err={err:.2e}',flush=True)
