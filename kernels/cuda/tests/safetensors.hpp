// Minimal read-only safetensors access for the test programs: mmap the file, parse the JSON header.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <memory>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace st {

// ---- a small JSON value ----
struct json {
    enum kind { null, boolean, number, string, array, object } k = null;
    double      num = 0;
    bool        b = false;
    std::string str;
    std::vector<json> arr;
    std::vector<std::pair<std::string, json>> obj;  // insertion order kept
    const json * get(const std::string & key) const {
        for (auto & kv : obj) if (kv.first == key) return &kv.second;
        return nullptr;
    }
    const json & at(const std::string & key) const {
        const json * j = get(key);
        if (!j) { fprintf(stderr, "json: missing key %s\n", key.c_str()); exit(2); }
        return *j;
    }
};

struct json_parser {
    const char * p, * e;
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r')) ++p; }
    [[noreturn]] void fail(const char * m) { fprintf(stderr, "json: %s\n", m); exit(2); }
    std::string str() {
        std::string s;
        if (*p != '"') fail("expected string");
        ++p;
        while (p < e && *p != '"') {
            if (*p == '\\') {
                ++p;
                switch (*p) {
                    case 'n': s += '\n'; break; case 't': s += '\t'; break; case 'r': s += '\r'; break;
                    case 'b': s += '\b'; break; case 'f': s += '\f'; break;
                    case 'u': {
                        unsigned c = (unsigned) strtoul(std::string(p + 1, 4).c_str(), nullptr, 16);
                        p += 4;
                        if (c < 0x80) s += (char) c;
                        else if (c < 0x800) { s += (char) (0xC0 | (c >> 6)); s += (char) (0x80 | (c & 0x3F)); }
                        else { s += (char) (0xE0 | (c >> 12)); s += (char) (0x80 | ((c >> 6) & 0x3F)); s += (char) (0x80 | (c & 0x3F)); }
                        break;
                    }
                    default: s += *p;
                }
                ++p;
            } else s += *p++;
        }
        ++p;
        return s;
    }
    json value() {
        ws();
        json j;
        if (p >= e) fail("unexpected end");
        if (*p == '{') {
            j.k = json::object; ++p; ws();
            if (*p == '}') { ++p; return j; }
            while (true) {
                ws(); std::string key = str(); ws();
                if (*p != ':') fail("expected :");
                ++p;
                j.obj.emplace_back(std::move(key), value());
                ws();
                if (*p == ',') { ++p; continue; }
                if (*p == '}') { ++p; break; }
                fail("expected , or }");
            }
        } else if (*p == '[') {
            j.k = json::array; ++p; ws();
            if (*p == ']') { ++p; return j; }
            while (true) {
                j.arr.push_back(value()); ws();
                if (*p == ',') { ++p; continue; }
                if (*p == ']') { ++p; break; }
                fail("expected , or ]");
            }
        } else if (*p == '"') { j.k = json::string; j.str = str(); }
        else if (!strncmp(p, "true", 4)) { j.k = json::boolean; j.b = true; p += 4; }
        else if (!strncmp(p, "false", 5)) { j.k = json::boolean; p += 5; }
        else if (!strncmp(p, "null", 4)) { p += 4; }
        else { char * end; j.k = json::number; j.num = strtod(p, &end); if (end == p) fail("bad number"); p = end; }
        return j;
    }
};
inline json parse_json(const char * s, size_t n) { json_parser jp{ s, s + n }; return jp.value(); }

struct tensor {
    std::string dtype;
    std::vector<size_t> shape;
    const uint8_t * data = nullptr;
    size_t bytes = 0;
    size_t count() const { size_t n = 1; for (auto d : shape) n *= d; return n; }
};

struct file {
    const uint8_t * base = nullptr;
    size_t size = 0;
    json header;
    std::map<std::string, tensor> t;
    explicit file(const std::string & path) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { perror(path.c_str()); exit(2); }
        struct stat sb; fstat(fd, &sb); size = (size_t) sb.st_size;
        base = (const uint8_t *) mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (base == MAP_FAILED) { perror("mmap"); exit(2); }
        uint64_t n; memcpy(&n, base, 8);
        header = parse_json((const char *) base + 8, n);
        for (auto & kv : header.obj) {
            if (kv.first == "__metadata__") continue;
            tensor x; x.dtype = kv.second.at("dtype").str;
            for (auto & d : kv.second.at("shape").arr) x.shape.push_back((size_t) d.num);
            auto & off = kv.second.at("data_offsets").arr;
            x.data = base + 8 + n + (size_t) off[0].num; x.bytes = (size_t) (off[1].num - off[0].num);
            t[kv.first] = x;
        }
    }
    ~file() { if (base) munmap((void *) base, size); }
    const tensor & at(const std::string & name) const {
        auto it = t.find(name);
        if (it == t.end()) { fprintf(stderr, "safetensors: no tensor %s\n", name.c_str()); exit(2); }
        return it->second;
    }
    std::string meta(const std::string & key) const {
        const json * m = header.get("__metadata__");
        const json * v = m ? m->get(key) : nullptr;
        return v ? v->str : std::string();
    }
};

}  // namespace st
