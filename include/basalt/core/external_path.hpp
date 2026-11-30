// include/basalt/core/external_path.hpp - resolves external sidecar/Engram paths stored in a .basalt pack's meta
// section across moved partitions and Windows/Linux dual-boot mounts.
#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace basalt::core {

inline std::string resolve_external_path(const std::string& pack_path, const std::string& stored) {
    namespace fs = std::filesystem;
    auto u8p = [](const std::string& s) {
        return fs::path(std::u8string(s.begin(), s.end()));
    };
    auto to_utf8 = [](const fs::path& p) {
        const auto u8 = p.u8string();
        return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
    };

    if (stored.empty()) return stored;

    std::error_code ec;
    if (fs::is_regular_file(u8p(stored), ec) && !ec) return stored;

    // Normalize separators so Windows paths stored in meta work under Linux too.
    std::string norm = stored;
    for (char& c : norm) {
        if (c == '\\') c = '/';
    }

    fs::path pack_dir = fs::absolute(u8p(pack_path), ec).parent_path();
    if (ec || pack_dir.empty()) {
        ec.clear();
        pack_dir = u8p(pack_path).parent_path();
    }

    const bool has_drive = norm.size() >= 2 && norm[1] == ':' &&
                           ((norm[0] >= 'A' && norm[0] <= 'Z') || (norm[0] >= 'a' && norm[0] <= 'z'));
    const bool is_abs = has_drive || (!norm.empty() && norm[0] == '/');
    if (!is_abs && !pack_dir.empty()) {
        const fs::path cand = pack_dir / u8p(norm);
        if (fs::is_regular_file(cand, ec) && !ec) return to_utf8(cand);
    }

    std::vector<std::string> comps;
    size_t pos = has_drive ? 2 : 0;
    while (pos < norm.size()) {
        while (pos < norm.size() && norm[pos] == '/') ++pos;
        if (pos >= norm.size()) break;
        size_t end = norm.find('/', pos);
        if (end == std::string::npos) end = norm.size();
        std::string part = norm.substr(pos, end - pos);
        if (!part.empty() && part != "." && part != "..") comps.push_back(std::move(part));
        pos = end;
    }
    if (comps.empty() || pack_dir.empty()) return stored;

    std::vector<fs::path> ancestors;
    fs::path cur = pack_dir;
    for (int depth = 0; depth < 12 && !cur.empty(); ++depth) {
        ancestors.push_back(cur);
        fs::path parent = cur.parent_path();
        if (parent == cur) break;
        cur = parent;
    }

    // Longest stored suffix first, matched against pack_dir and its ancestors.
    for (size_t start = 0; start < comps.size(); ++start) {
        fs::path suffix;
        for (size_t i = start; i < comps.size(); ++i) suffix /= u8p(comps[i]);
        for (const fs::path& anc : ancestors) {
            ec.clear();
            const fs::path cand = anc / suffix;
            if (fs::is_regular_file(cand, ec) && !ec) return to_utf8(cand);
        }
    }

    return stored;
}

}  // namespace basalt::core
