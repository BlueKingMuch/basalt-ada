#include "models/deepseek41/engram_reader.hpp"
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <stdexcept>
namespace basalt::models::deepseek41 {
struct EngramReader::Impl {
    struct Table {
        uint64_t base = 0, rows = 0;
        ngram::PleReader weights, scales;
    };
    struct Part {
        std::vector<uint32_t> rows;
        std::vector<size_t> positions;
        std::vector<uint8_t> weights, scales;
        ngram::PleReader::Ticket wt, st;
    };
    struct Pending { uint8_t* out = nullptr; std::vector<Part> parts; };
    ngram::PleReader native;
    std::vector<std::unique_ptr<Table>> tables;
    std::map<uint32_t,std::unique_ptr<Pending>> pending;
    std::vector<std::unique_ptr<Pending>> free_pending;
    std::mutex mutex;
    uint32_t next = 0;
    ~Impl() {
        // Finish all I/O before releasing buffers owned by outstanding tickets.
        for (auto& t : tables) { t->weights.close(); t->scales.close(); }
    }
};
EngramReader::EngramReader() : impl_(new Impl) {}
EngramReader::~EngramReader() = default;
bool EngramReader::open(const std::string& path, uint64_t offset, uint64_t rows, uint32_t row_bytes,
                        const std::vector<ExternalEngramTable>& external, std::string& err,
                        uint32_t max_inflight, uint64_t cache_rows) {
    impl_.reset(new Impl);
    if (external.empty()) return impl_->native.open(path, offset, rows, max_inflight, cache_rows, err, row_bytes);
    if (row_bytes != 264) { err = "external Engram row must have 256 weights + 8 scales"; return false; }
    const uint32_t inflight = std::max<uint32_t>(64u, max_inflight);
    const uint64_t per_table_cache = std::max<uint64_t>(1ull << 16, cache_rows / std::max<size_t>(1, external.size()));
    uint64_t base = 0;
    for (const auto& e : external) {
        std::error_code ec;
        const uint64_t size = std::filesystem::file_size(std::filesystem::path(std::u8string(e.path.begin(), e.path.end())), ec);
        auto fits = [&](uint64_t a, uint64_t stride) { return a <= size && e.rows <= (size-a)/stride; };
        if (ec || !e.rows || !fits(e.weights_offset,256) || !fits(e.scales_offset,8) ||
            base > rows || e.rows > rows-base) {
            err = "external Engram file range invalid: " + e.path; return false;
        }
        auto t = std::make_unique<Impl::Table>(); t->base = base; t->rows = e.rows;
        if (!t->weights.open(e.path,e.weights_offset,e.rows,inflight,per_table_cache,err,256) ||
            !t->scales.open(e.path,e.scales_offset,e.rows,inflight,per_table_cache,err,8)) return false;
        base += e.rows; impl_->tables.push_back(std::move(t));
    }
    if (base != rows || rows > UINT32_MAX) { err = "external Engram row count mismatch"; return false; }
    return true;
}
bool EngramReader::open_ram(const std::string& path, uint64_t offset, uint64_t rows, std::string& err,
                            uint32_t row_bytes, bool lock) {
    impl_.reset(new Impl);
    return impl_->native.open_ram(path, offset, rows, err, row_bytes, lock);
}
void EngramReader::lock_ram() {
    if (impl_->tables.empty()) impl_->native.lock_ram();
}
bool EngramReader::locked() const {
    return impl_->tables.empty() && impl_->native.locked();
}
uint64_t EngramReader::ram_bytes() const {
    return impl_->tables.empty() ? impl_->native.ram_bytes() : 0;
}
EngramReader::Ticket EngramReader::issue(const uint32_t* rows, size_t n, uint8_t* out) {
    if (impl_->tables.empty()) return {impl_->native.issue(rows,n,out).id};
    std::unique_ptr<Impl::Pending> p;
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        if (!impl_->free_pending.empty()) {
            p = std::move(impl_->free_pending.back());
            impl_->free_pending.pop_back();
        }
    }
    if (!p) p = std::make_unique<Impl::Pending>();
    p->out = out;
    p->parts.resize(impl_->tables.size());
    for (auto& x : p->parts) {
        x.rows.clear();
        x.positions.clear();
        x.wt = {};
        x.st = {};
    }
    // Allocate and validate all parts before starting any asynchronous read.
    for (size_t i=0;i<n;++i) {
        size_t j=0;
        for (;j<impl_->tables.size();++j) {
            const auto& t=*impl_->tables[j];
            if (rows[i]>=t.base && rows[i]-t.base<t.rows) {
                p->parts[j].rows.push_back((uint32_t)(rows[i]-t.base));
                p->parts[j].positions.push_back(i); break;
            }
        }
        if (j==impl_->tables.size()) throw std::out_of_range("external Engram row id");
    }
    for (auto& x:p->parts) { x.weights.resize(x.rows.size()*256); x.scales.resize(x.rows.size()*8); }
    // Keep pending storage alive even if submission throws after one of the readers accepted work.
    std::lock_guard<std::mutex> lock(impl_->mutex);
    do { ++impl_->next; } while (!impl_->next || impl_->pending.count(impl_->next));
    uint32_t id=impl_->next; auto* raw=p.get(); impl_->pending.emplace(id,std::move(p));
    for (size_t j=0;j<raw->parts.size();++j) {
        auto& x=raw->parts[j]; if (x.rows.empty()) continue;
        auto& t=*impl_->tables[j];
        x.wt=t.weights.issue(x.rows.data(),x.rows.size(),x.weights.data());
        x.st=t.scales.issue(x.rows.data(),x.rows.size(),x.scales.data());
    }
    return {id};
}
bool EngramReader::collect(Ticket ticket, std::string& err) {
    if (impl_->tables.empty()) return impl_->native.collect({ticket.id},err);
    std::unique_ptr<Impl::Pending> p;
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        auto it=impl_->pending.find(ticket.id);
        if (it==impl_->pending.end()) { err="unknown Engram ticket"; return false; }
        p=std::move(it->second); impl_->pending.erase(it);
    }
    bool ok=true;
    for (size_t j=0;j<p->parts.size();++j) {
        auto& x=p->parts[j]; if (x.rows.empty()) continue;
        auto& t=*impl_->tables[j]; std::string why;
        if (!t.weights.collect(x.wt,why)) { err=why; ok=false; }
        if (!t.scales.collect(x.st,why)) { err=why; ok=false; }
        if (ok) for (size_t i=0;i<x.rows.size();++i) {
            auto* dst=p->out+x.positions[i]*264;
            std::memcpy(dst,x.weights.data()+i*256,256);
            std::memcpy(dst+256,x.scales.data()+i*8,8);
        }
    }
    p->out = nullptr;
    for (auto& x : p->parts) {
        x.rows.clear();
        x.positions.clear();
        x.wt = {};
        x.st = {};
    }
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        if (impl_->free_pending.size() < 32) impl_->free_pending.push_back(std::move(p));
    }
    return ok;
}
bool EngramReader::ready(Ticket ticket) const {
    if (impl_->tables.empty()) return impl_->native.ready({ticket.id});
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto it = impl_->pending.find(ticket.id);
    if (it == impl_->pending.end()) return true;
    const auto& p = *it->second;
    for (size_t j = 0; j < p.parts.size(); ++j) {
        const auto& x = p.parts[j];
        if (x.rows.empty()) continue;
        const auto& t = *impl_->tables[j];
        if (!t.weights.ready(x.wt) || !t.scales.ready(x.st)) return false;
    }
    return true;
}
}
