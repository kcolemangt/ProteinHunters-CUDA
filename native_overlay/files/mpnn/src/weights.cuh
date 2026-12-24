

#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace mpnn {

struct Weights {
    std::unordered_map<std::string, size_t> offset;
    std::unordered_map<std::string, size_t> count;
    float* device = nullptr;
    size_t floats = 0;

    Weights() = default;
    Weights(const Weights&) = delete;
    Weights& operator=(const Weights&) = delete;
    ~Weights() { if (device) cudaFree(device); }

    bool load(const std::string& path) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { fprintf(stderr, "cf-mpnn: no weight blob at %s\n", path.c_str()); return false; }
        std::string header;
        for (int c; (c = fgetc(f)) != EOF && c != '\0'; ) header.push_back((char)c);
        long start = ftell(f);
        fseek(f, 0, SEEK_END);
        size_t bytes = ftell(f) - start;
        fseek(f, start, SEEK_SET);
        std::vector<float> host(bytes / 4);
        if (fread(host.data(), 1, bytes, f) != bytes) { fclose(f); return false; }
        fclose(f);
        std::unordered_map<std::string, size_t> newOffset, newCount;
        for (size_t p = 0; (p = header.find("\"name\": \"", p)) != std::string::npos; ) {
            p += 9;
            size_t e = header.find('"', p);
            std::string name = header.substr(p, e - p);
            size_t o = header.find("\"offset\": ", e), b = header.find("\"bytes\": ", e);
            if (o == std::string::npos || b == std::string::npos) break;
            newOffset[name] = strtoul(header.c_str() + o + 10, nullptr, 10) / 4;
            newCount[name] = strtoul(header.c_str() + b + 9, nullptr, 10) / 4;
            p = e;
        }
        float* replacement = nullptr;
        if (cudaMalloc(&replacement, bytes) != cudaSuccess) return false;
        if (cudaMemcpy(replacement, host.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(replacement);
            return false;
        }
        if (device) cudaFree(device);
        device = replacement;
        floats = host.size();
        offset.swap(newOffset);
        count.swap(newCount);
        return true;
    }

    const float* at(const std::string& name) const {
        auto it = offset.find(name);
        if (it == offset.end()) {
            fprintf(stderr, "cf-mpnn: weight blob has no tensor '%s'\n", name.c_str());
            exit(2);
        }
        return device + it->second;
    }
};

}
