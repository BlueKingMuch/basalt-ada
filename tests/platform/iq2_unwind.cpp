// Synthetic Windows-unwinder validation: never calls the IQ2 arithmetic leaf.
#include <windows.h>
#include <vector>
#include <cstring>
#include <cstdio>
#include <cstdint>
#include "iq2_unwind_specs.hpp"
extern "C" unsigned char phase1a_iq2_dot_nt1, phase1a_iq2_dot_nt2;
static const int pushed[]={15,14,13,12,6,7,5,3};
static const int pushend[]={2,4,6,8,9,10,11,12};
int main() {
    unsigned char* funcs[]={&phase1a_iq2_dot_nt1,&phase1a_iq2_dot_nt2};
    int checked=0;
    for(int n=0;n<2;++n) {
        const auto& s=specs[n];
        for(int pc:s.pcs) {
            alignas(16) unsigned char stack[4096]{};
            auto entry=(DWORD64)(stack+2048+8), sp=entry;
            const DWORD64 caller=(DWORD64)&main;
            std::memcpy((void*)sp,&caller,8);
            CONTEXT c{}; c.ContextFlags=CONTEXT_ALL;
            auto* g=&c.Rax;
            DWORD64 expected[16]{};
            M128A expected_x[16]{};
            for(int i=0;i<16;++i) {
                g[i]=expected[i]=0x1234000000000000ULL+i*0x10101ULL;
                expected_x[i].Low=0x4567000000000000ULL+i;
                expected_x[i].High=0x2345000000000000LL+i;
                (&c.Xmm0)[i]=expected_x[i];
            }
            for(int i=0;i<8;++i) if(pc>=pushend[i]) {
                sp-=8; std::memcpy((void*)sp,&expected[pushed[i]],8);
            }
            if(pc>=19) sp-=s.alloc;
            for(auto m:s.saves) if(pc>=m.end)
                std::memcpy((void*)(sp+m.slot),&expected_x[m.reg],16);
            // Past the prologue, assume the body clobbered every saved register.
            if(pc>=s.prolog) {
                for(int r:pushed) g[r]=0xBAD0000000000000ULL+r;
                for(int r=6;r<16;++r) (&c.Xmm0)[r]={0xBAD0000000000000ULL+(unsigned)r,0};
            }
            for(auto m:s.restores) if(pc>=m.end)
                std::memcpy(&(&c.Xmm0)[m.reg],(void*)(sp+m.slot),16);
            if(pc>=s.addend) sp+=s.alloc;
            for(int i=0;i<8;++i) if(pc>=s.popends[i]) {
                std::memcpy(&g[pushed[7-i]],(void*)sp,8); sp+=8;
            }
            c.Rsp=sp; c.Rip=(DWORD64)(funcs[n]+pc);
            DWORD64 image=0, establisher=0; void* handler_data=nullptr;
            auto* rf=RtlLookupFunctionEntry(c.Rip,&image,nullptr);
            if(!rf) { std::printf("FAIL missing runtime entry nt%d pc%d\n",n+1,pc); return 1; }
            RtlVirtualUnwind(UNW_FLAG_NHANDLER,image,c.Rip,rf,&c,&handler_data,&establisher,nullptr);
            if(c.Rip!=caller || c.Rsp!=entry+8) {
                std::printf("FAIL stack nt%d pc%d rip=%llx rsp_delta=%lld\n",n+1,pc,c.Rip,(long long)(c.Rsp-entry)); return 2;
            }
            for(int r:pushed) if(g[r]!=expected[r]) {
                std::printf("FAIL GPR nt%d pc%d reg%d\n",n+1,pc,r); return 3;
            }
            for(int r=6;r<16;++r) if(std::memcmp(&(&c.Xmm0)[r],&expected_x[r],16)) {
                std::printf("FAIL XMM nt%d pc%d reg%d\n",n+1,pc,r); return 4;
            }
            ++checked;
        }
    }
    std::printf("PASS Windows runtime lookup + virtual unwind at %d instruction boundaries; no IQ2 arithmetic executed\n",checked);
    return 0;
}
