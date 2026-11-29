// Host-only pack/read contract check; does not load the CUDA runtime.
#include "models/deepseek41/pack.hpp"
#include "models/deepseek41/engram_rows.hpp"
#include <cstdio>
#include <stdexcept>
using namespace basalt::models::deepseek41;
int main(int argc,char** argv) {
 if(argc!=2) return 2;
 Pack p;std::string err;
 if(!open_pack(argv[1],p,err)) { std::fprintf(stderr,"%s\n",err.c_str());return 1; }
 const auto& e=p.engram;
 if(p.geo.n_layers!=40 || p.geo.n_expert!=384 || e.external_fp8.size()!=2 || e.type!=kEngramExternalFp8 ||
    e.hash.token_map.size()!=129280 || e.rows!=768022850) return 3;
 EngramReader reader;
 if(!reader.open(argv[1],e.file_offset,e.rows,e.row_bytes,e.external_fp8,err)) {std::fprintf(stderr,"%s\n",err.c_str());return 4;}
 const int32_t tokens[4]={2,1000,129279,42};
 std::vector<int32_t> ids(4*e.hash.n_cols());
 for(size_t l=0;l<e.layers.size();++l) {
    engram_hash(e.hash,(int)l,tokens,4,0,nullptr,ids.data());
    std::vector<uint32_t> rows(ids.begin(),ids.end());std::vector<uint8_t> raw(rows.size()*e.row_bytes);
    auto ticket=reader.issue(rows.data(),rows.size(),raw.data());
    if(!reader.collect(ticket,err)) {std::fprintf(stderr,"%s\n",err.c_str());return 5;}
    std::vector<float> values(e.row_values);
    for(size_t i=0;i<rows.size();++i) engram_row_f32(e.type,e.row_values,raw.data()+i*e.row_bytes,values.data());
    std::printf("hash layer %d:",e.layers[l]);for(int id:ids)std::printf(" %d",id);std::printf("\n");
 }
 std::printf("PASS host pack: %d layers, %d experts/layer, %zu tensors, %llu external rows; 192 hashed rows read\n",
             p.geo.n_layers,p.geo.n_expert,p.tensors.size(),(unsigned long long)e.rows);
 return 0;
}
