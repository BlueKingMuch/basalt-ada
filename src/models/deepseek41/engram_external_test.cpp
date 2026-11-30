#include "basalt/core/external_path.hpp"
#include "models/deepseek41/engram_reader.hpp"
#include "models/deepseek41/engram_rows.hpp"
#include <array>
#include <bit>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
using namespace basalt::models::deepseek41;
static void require(bool b,const char* why) { if (!b) throw std::runtime_error(why); }
static float reference(int c,int scale) {
    int bits=c&127, e=bits/8, m=bits%8;
    double x=e ? (1.0+m/8.0)*std::pow(2.0,e-7) : (m/8.0)*std::pow(2.0,-6);
    return static_cast<float>(((c&128)?-x:x)*std::pow(2.0,scale-127));
}
int main(int argc,char** argv) {
 try {
    std::array<uint8_t,264> row{}; std::array<float,256> got{};
    uint64_t checked=0;
    for(int e=0;e<255;++e) for(int code=0;code<256;++code) {
        if((code&127)==127) continue;
        row.fill((uint8_t)code); for(int b=0;b<8;++b) row[256+b]=(uint8_t)e;
        engram_row_f32(kEngramExternalFp8,256,row.data(),got.data());
        float want=reference(code,e);
        require(std::bit_cast<uint32_t>(got[0])==std::bit_cast<uint32_t>(want),"FP8 reference mismatch"); ++checked;
    }
    std::mt19937 rng(17);
    for(int sample=0;sample<512;++sample) {
        for(int i=0;i<256;++i) { row[i]=(uint8_t)rng();if((row[i]&127)==127)row[i]^=1; }
        for(int b=0;b<8;++b)row[256+b]=(uint8_t)(rng()%255);
        engram_row_f32(kEngramExternalFp8,256,row.data(),got.data());
        for(int i=0;i<256;++i)
            require(std::bit_cast<uint32_t>(got[i])==std::bit_cast<uint32_t>(reference(row[i],row[256+i/32])),"mixed-scale row mismatch");
    }
    for(int which=0;which<2;++which) {
        row.fill(0); row[which?256:0]=255; bool rejected=false;
        try { engram_row_f32(kEngramExternalFp8,256,row.data(),got.data()); } catch(const std::runtime_error&) { rejected=true; }
        require(rejected,"nonfinite input not rejected");
    }
    auto dir=std::filesystem::temp_directory_path()/("basalt-engram-test-"+std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);
    struct Cleanup { std::filesystem::path p; ~Cleanup(){ std::error_code ec;std::filesystem::remove_all(p,ec); } } cleanup{dir};
    std::vector<ExternalEngramTable> tables;
    std::vector<std::vector<uint8_t>> source;
    for(int l=0;l<2;++l) {
        std::vector<uint8_t> data(16384); for(size_t i=0;i<data.size();++i) data[i]=(uint8_t)(i*31+l*67);
        auto file=dir/("table"+std::to_string(l)+".bin");
        { std::ofstream f(file,std::ios::binary); f.write((char*)data.data(),data.size()); }
        // Cross-page rows, non-contiguous scale and weight ranges, distinct layer offsets.
        tables.push_back({file.string(),17,3977ull+(unsigned)l*53,233ull+(unsigned)l*17}); source.push_back(data);
    }
    std::string err;
    {
        EngramReader reader; require(reader.open("",0,34,264,tables,err),err.c_str());
        std::vector<uint32_t> ids={0,16,17,33,3,19,0,33};
        std::vector<uint8_t> a(ids.size()*264),b(a.size());
        auto ta=reader.issue(ids.data(),ids.size(),a.data()); auto tb=reader.issue(ids.data(),ids.size(),b.data());
        require(reader.collect(tb,err),err.c_str()); require(reader.collect(ta,err),err.c_str());
        for(size_t i=0;i<ids.size();++i) {
            size_t l=ids[i]/17, r=ids[i]%17; const auto& t=tables[l];
            require(!std::memcmp(a.data()+264*i,source[l].data()+t.weights_offset+256*r,256),"weight row mismatch");
            require(!std::memcmp(a.data()+264*i+256,source[l].data()+t.scales_offset+8*r,8),"scale row mismatch");
        }
        require(a==b,"concurrent/cached ticket mismatch");
        bool rejected=false; uint32_t invalid=34;
        try { reader.issue(&invalid,1,a.data()); } catch(const std::out_of_range&) { rejected=true; }
        require(rejected,"out-of-range row accepted");
        require(!reader.collect(ta,err),"duplicate collect accepted");
        reader.issue(ids.data(),ids.size(),a.data()); // Destructor must drain before freeing its own buffers.
    }
    {
        EngramReader reader; auto bad=tables; bad[0].weights_offset=UINT64_MAX;
        require(!reader.open("",0,34,264,bad,err),"invalid file range accepted");
        require(!reader.open("",0,35,264,tables,err),"wrong total row count accepted");
    }
    {
        EngramReader reader;
        require(reader.open(tables[0].path,tables[0].weights_offset,17,144,{},err),err.c_str());
        uint32_t ids[]={16,0,7};std::vector<uint8_t> raw(3*144);
        auto ticket=reader.issue(ids,3,raw.data());require(reader.collect(ticket,err),err.c_str());
        for(int i=0;i<3;++i)require(!std::memcmp(raw.data()+i*144,source[0].data()+tables[0].weights_offset+ids[i]*144,144),"native reader regression");
    }
    {
        auto root=dir/"reloc";
        auto ds_pack=root/"AI"/"Basalt-data"/"models"/"ds.basalt";
        auto ds_ext=root/"AI"/"Basalt-data"/"models"/"ds.engram"/"engram-layers.1"/"engram-L1.safetensors";
        auto hy_pack=root/"AI"/"Basalt-data"/"models"/"hy4.basalt";
        auto hy_ext=root/"AI"/"Strata-data"/"models"/"Hy4-Flash-Strata"/"Hy4-Flash-Engram-Q8.strata";
        std::filesystem::create_directories(ds_ext.parent_path());
        std::filesystem::create_directories(hy_ext.parent_path());
        { std::ofstream(ds_ext,std::ios::binary)<<"x"; std::ofstream(hy_ext,std::ios::binary)<<"y"; }
        auto r1=basalt::core::resolve_external_path(ds_pack.string(),R"(Z:\old\AI\Basalt-data\models\ds.engram\engram-layers.1\engram-L1.safetensors)");
        require(std::filesystem::equivalent(r1,ds_ext),"relocated DeepSeek external path not resolved");
        auto r2=basalt::core::resolve_external_path(hy_pack.string(),R"(Z:\old\AI\Strata-data\models\Hy4-Flash-Strata\Hy4-Flash-Engram-Q8.strata)");
        require(std::filesystem::equivalent(r2,hy_ext),"relocated Hy4 external path not resolved");
        auto r3=basalt::core::resolve_external_path(hy_pack.string(),hy_ext.string());
        require(r3==hy_ext.string(),"existing path should be returned unchanged");
        auto r4=basalt::core::resolve_external_path(hy_pack.string(),R"(Z:\nonexistent\missing.strata)");
        require(r4==R"(Z:\nonexistent\missing.strata)","missing path should remain unchanged");
    }
    if(argc==3) {
        std::vector<ExternalEngramTable> real={{argv[1],384006168,3072049576ull,232},
                                              {argv[2],384016682,3072133736ull,232}};
        EngramReader reader; require(reader.open("",0,768022850,264,real,err),err.c_str());
        std::vector<uint32_t> ids={0,1,384006167,384006168,384006169,768022849};
        std::vector<uint8_t> raw(ids.size()*264);
        auto t=reader.issue(ids.data(),ids.size(),raw.data()); require(reader.collect(t,err),err.c_str());
        for(size_t i=0;i<ids.size();++i) {
            int l=ids[i]>=384006168; uint64_t r=ids[i]-(l?384006168:0);
            std::ifstream f(real[l].path,std::ios::binary); std::array<uint8_t,264> expected{};
            f.seekg(real[l].weights_offset+r*256); f.read((char*)expected.data(),256);
            f.seekg(real[l].scales_offset+r*8); f.read((char*)expected.data()+256,8);
            require(!std::memcmp(expected.data(),raw.data()+i*264,264),"real table row mismatch");
            engram_row_f32(kEngramExternalFp8,256,expected.data(),got.data());
            for(int j=0;j<256;++j) require(std::bit_cast<uint32_t>(got[j])==std::bit_cast<uint32_t>(reference(expected[j],expected[256+j/32])),"real dequant mismatch");
        }
        std::printf("real tables: 6 boundary rows, bytes and FP32 values exact\n");
    }
    std::printf("PASS: %llu FP8 code/scale pairs; split-file reader, mixed layers, cache, pending tickets, bounds\n",(unsigned long long)checked);
    return 0;
 } catch(const std::exception& e) { std::fprintf(stderr,"FAIL: %s\n",e.what()); return 1; }
}
