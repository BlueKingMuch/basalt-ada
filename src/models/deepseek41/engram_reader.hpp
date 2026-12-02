// DeepSeek external FP8 tables: reuse the asynchronous row reader, without loading the tables into RAM.
#pragma once
#include "basalt/ngram/ple_reader.hpp"
#include <memory>
#include <string>
#include <vector>
namespace basalt::models::deepseek41 {
struct ExternalEngramTable {
    std::string path;
    uint64_t rows = 0, weights_offset = 0, scales_offset = 0;
};
class EngramReader {
public:
    struct Ticket { uint32_t id = 0; };
    EngramReader();
    ~EngramReader();
    bool open(const std::string& path, uint64_t offset, uint64_t rows, uint32_t row_bytes,
              const std::vector<ExternalEngramTable>& tables, std::string& err,
              uint32_t max_inflight = 256, uint64_t cache_rows = 1 << 20);
    bool open_ram(const std::string& path, uint64_t offset, uint64_t rows, std::string& err,
                  uint32_t row_bytes, bool lock = true);
    void lock_ram();
    bool locked() const;
    uint64_t ram_bytes() const;
    Ticket issue(const uint32_t* rows, size_t n, uint8_t* out);
    bool collect(Ticket ticket, std::string& err);
    bool ready(Ticket ticket) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
