#include "basalt/kernels/cpu/iq_avx2.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/ggml/ggml.h"
#define GGML_COMMON_DECL_CPP
#include "basalt/ggml/ggml_common.h"
#include <vector>
#include <array>
#include <fstream>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <stdexcept>
#include <string>
#include "basalt/log.hpp"
namespace C=basalt::kernels::cpu;
namespace basalt::kernels::cpu {void iq256_gu_rows_production(int,const uint8_t*,size_t,size_t,int,const void*const*,int,float*const*,int,int);}
extern "C" void phase1a_iq2_dot_nt1(const uint8_t*,int,const void*,float*);
extern "C" void phase1a_iq2_dot_nt2(const uint8_t*,int,const void*,const void*,float*);
extern "C" const unsigned char phase1a_iq2_blob[];
std::vector<uint8_t> load(const char*p){std::ifstream f(p,std::ios::binary);if(!f)throw std::runtime_error(p);return {std::istreambuf_iterator<char>(f),{}};}
void req(bool v,const char*s){if(!v)throw std::runtime_error(s);}
uint64_t hash(const void*p,size_t n){uint64_t h=14695981039346656037ULL;auto q=(const uint8_t*)p;while(n--)h=(h^*q++)*1099511628211ULL;return h;}
uint32_t rnd(uint64_t&s){s^=s<<13;s^=s>>7;s^=s<<17;return uint32_t(s);}
// The IQ2ABF1 oracle stores ten IQ2_S blocks per row.
constexpr int kBlocks = 10;
constexpr int kCols = kBlocks * QK_K;
constexpr size_t kRowBytes = kBlocks * sizeof(block_iq2_s);
void check(const uint8_t*w,int rows,const void*const*acts,int nt,const char*tag){
 const int n=kCols;const size_t rb=kRowBytes,up=rows*rb;std::vector<float>a(nt*640,-12345.f),b=a;float*ap[8],*bp[8];for(int t=0;t<nt;t++){ap[t]=a.data()+640*t;bp[t]=b.data()+640*t;}
 for(auto range:std::array<std::pair<int,int>,3>{{{0,rows},{1,rows-1},{3,4}}}){std::fill(a.begin(),a.end(),-12345.f);std::fill(b.begin(),b.end(),-12345.f);C::iq256_gu_rows_production(22,w,rb,up,n,acts,nt,ap,range.first,range.second);C::iq256_gu_rows(22,w,rb,up,n,acts,nt,bp,range.first,range.second);req(!memcmp(a.data(),b.data(),a.size()*4),"GU mismatch/guard");}
 for(int t=0;t<nt;t++){std::vector<float>single(640,-12345.f);float*sp[]={single.data()};const void*sa[]={acts[t]};C::iq256_gu_rows(22,w,rb,up,n,sa,1,sp,3,4);req(!memcmp(&single[3],&bp[t][3],4),"token position/batch width mismatch");}
 double ma=0,mr=0;unsigned values=0;std::vector<float>wf(n),yf(n);auto wt=ggml_get_type_traits(GGML_TYPE_IQ2_S);req(wt&&wt->to_float,"missing IQ2 dequantizer");
 for(int bank=0;bank<2;bank++){
  std::fill(a.begin(),a.end(),0.f);C::iq256_rows_base(22,w+bank*up,rb,n,acts,nt,ap,0,rows);
  if(nt<=2)for(int r=0;r<rows;r++){float z[2];if(nt==1)phase1a_iq2_dot_nt1(w+bank*up+r*rb,kBlocks,acts[0],z);else phase1a_iq2_dot_nt2(w+bank*up+r*rb,kBlocks,acts[0],acts[1],z);for(int t=0;t<nt;t++){req(!memcmp(&z[t],&ap[t][r],4),"dot mismatch vs current MSVC");values++;}}
  for(int r=0;r<std::min(8,rows);r++){wt->to_float(w+bank*up+r*rb,wf.data(),n);for(int t=0;t<nt;t++){auto aq=(const block_q8_K*)acts[t];for(int k=0;k<n;k++)yf[k]=aq[k/256].d*float(aq[k/256].qs[k%256]);double v=0;for(int k=0;k<n;k++)v+=double(wf[k])*double(yf[k]);double e=fabs(double(ap[t][r])-v);ma=std::max(ma,e);mr=std::max(mr,e/std::max(.001,fabs(v)));}}
 }
 printf("PARITY tag=%s nt=%d rows=%d dot_values=%u GU_ranges=3 bitwise=PASS max_abs_double=%.9g max_rel_double=%.9g output_fnv=%016llx\n",tag,nt,rows,values,ma,mr,(unsigned long long)hash(b.data(),b.size()*4));
}
int main(int argc, char** argv){try{
 if (!C::cpu_avx2_ok() || C::cpu_avxvnni_ok()) return 77; req(!(std::getenv("BASALT_TEST_IQ2_NT1") && !std::strcmp(std::getenv("BASALT_TEST_IQ2_NT1"),"0")),"BASALT_TEST_IQ2_NT1=0 disables dispatch"); if(argc == 3) { auto blob=load(argv[2]);req(!memcmp(blob.data(),phase1a_iq2_blob,blob.size()),"embedded blob differs");auto f=load(argv[1]);req(f.size()>=12 && !memcmp(f.data(),"IQ2ABF1\0",8),"fixture magic");uint32_t count;memcpy(&count,f.data()+8,4);size_t p=12;
 for(unsigned i=0;i<count;i++){uint32_t nt,ab;memcpy(&nt,f.data()+p,4);memcpy(&ab,f.data()+p+4,4);p+=8;auto w=f.data()+p;p+=2*640*kRowBytes;const void*acts[8];for(unsigned t=0;t<nt;t++){acts[t]=f.data()+p;p+=ab;}check(w,640,acts,nt,"real");}req(p==f.size(),"fixture length"); }
 uint64_t seed=0x1234567;std::vector<uint8_t>w(2*16*kRowBytes);std::vector<block_q8_K> q(8*kBlocks);std::vector<float>x(kCols);const void*acts[8];for(int t=0;t<8;t++){for(auto&v:x)v=(int(rnd(seed)%2001)-1000)*.001f;C::quantize_q8_K_avx2(x.data(),q.data()+t*kBlocks,kCols);acts[t]=q.data()+t*kBlocks;}
 for(int pattern=0;pattern<3;pattern++){for(auto&v:w)v=pattern==0?uint8_t(rnd(seed)):pattern==1?0xff:0;for(size_t p=0;p<w.size();p+=sizeof(block_iq2_s)){uint16_t d=uint16_t(0x1400|(rnd(seed)&1023));memcpy(w.data()+p,&d,2);}for(int nt=1;nt<=8;nt++)check(w.data(),16,acts,nt,"random-extreme");}
 puts("IQ2_NT1_PARITY PASS source_recompiled_oracle=1 dispatch_and_raw_dots_bitwise=1");return 0;
}catch(const std::exception&e){basalt::log::error("iq2 nt1 test", "%s", e.what());return 1;}}
