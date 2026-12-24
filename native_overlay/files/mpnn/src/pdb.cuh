
#include <array>
#include <cctype>
#include <algorithm>

#pragma once
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <tuple>

namespace mpnn {

struct Backbone {
    std::vector<float> X;
    std::vector<int> R_idx;
    std::vector<int> chainLabel;
    std::vector<int> chainMask;
    std::vector<int> mask;
    std::vector<char> chainId;
    std::vector<int> S;
    std::vector<float> ligXYZ;
    std::vector<int> ligElem;
    int L = 0, A = 0;
};

inline int atomicNumber(const char* sym) {
    static const char* n[] = {"H","HE","LI","BE","B","C","N","O","F","NE","NA","MG","AL",
        "SI","P","S","CL","AR","K","CA","SC","TI","V","CR","MN","FE","CO","NI","CU","ZN",
        "GA","GE","AS","SE","BR","KR","RB","SR","Y","ZR","NB","MO","TC","RU","RH","PD",
        "AG","CD","IN","SN","SB","TE","I","XE"};
    char up[3] = {0,0,0};
    int k = 0;
    for (int i = 0; sym[i] && k < 2; ++i)
        if (!isspace((unsigned char)sym[i])) up[k++] = toupper((unsigned char)sym[i]);
    for (int i = 0; i < (int)(sizeof n / sizeof *n); ++i)
        if (!strcmp(up, n[i])) return i + 1;
    return 0;
}

inline int restypeIndex(const char* three) {
    static const char* n[20] = {"ALA","CYS","ASP","GLU","PHE","GLY","HIS","ILE","LYS","LEU",
                                "MET","ASN","PRO","GLN","ARG","SER","THR","VAL","TRP","TYR"};
    for (int i = 0; i < 20; ++i) if (!strncmp(three, n[i], 3)) return i;
    return 20;
}

inline bool isProteinResidue(const char* three) {
    // The public LigandMPNN parser uses ProDy's protein selection. Modified
    // amino acids remain protein residues, with unknown sequence identity.
    static const char* names[] = {"ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
        "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL","CYX","LYN","SEP","CSO",
        "HID","HISP","ASH","PTR","SEC","MEN","HSE","HIE","HIP","TYM","PHD","GLX","MSE",
        "ARN","ASX","GLH","XLE","XAA","HISE","CSB","TPO","HSD","HISD","CME","HSP"};
    for (const char* name : names) if (!strncmp(three, name, 3) && (strlen(name) == 3 || three[3] == name[3])) return true;
    return false;
}

inline bool readDecodingOrder(const std::string& path, int length, std::vector<int>& order) {
    FILE* stream = fopen(path.c_str(), "rb");
    if (!stream) { fprintf(stderr, "cf-mpnn: cannot open decoding order %s\n", path.c_str()); return false; }
    order.resize(length);
    bool exact = fread(order.data(), sizeof(int), length, stream) == (size_t)length && fgetc(stream) == EOF;
    fclose(stream);
    if (!exact) { fprintf(stderr, "cf-mpnn: decoding order must contain exactly %d int32 indices\n", length); return false; }
    std::vector<bool> seen(length, false);
    for (int index : order) {
        if (index < 0 || index >= length || seen[index]) {
            fprintf(stderr, "cf-mpnn: decoding order is not a permutation of [0,%d)\n", length);
            return false;
        }
        seen[index] = true;
    }
    return true;
}

inline bool readBackbone(const std::string& path, const std::string& designChains,
                         Backbone& bb) {
    FILE* f = fopen(path.c_str(), "r");
    if (!f) { fprintf(stderr, "cf-mpnn: cannot open %s\n", path.c_str()); return false; }
    char line[256];
    std::vector<char> order;
    std::vector<std::tuple<char,int,char>> keys;
    std::vector<int> restype;
    std::vector<std::array<float,12>> coords;
    std::vector<std::array<bool,4>> present;
    while (fgets(line, sizeof line, f)) {
        if (!strncmp(line, "ENDMDL", 6)) break; // ProDy uses the first model.
        bool atom = !strncmp(line, "ATOM  ", 6), hetero = !strncmp(line, "HETATM", 6);
        if (!atom && !hetero) continue;
        if (strlen(line) < 54) continue;
        if (line[16] != ' ' && line[16] != 'A') continue;
        if (strlen(line) >= 60 && std::string(line + 54, 6).find_first_not_of(' ') != std::string::npos
            && atof(std::string(line + 54, 6).c_str()) <= 0.f) continue;
        if (!isProteinResidue(line + 17)) {

            if (!strncmp(line + 17, "HOH", 3)) continue;
            if (strlen(line) < 78) {
                fprintf(stderr, "cf-mpnn: ligand atom lacks its PDB element column\n");
                fclose(f);
                return false;
            }
            char sym[3] = {line[76], line[77], 0};
            int z = atomicNumber(sym);
            if (!z) continue;
            bb.ligXYZ.push_back((float)atof(std::string(line + 30, 8).c_str()));
            bb.ligXYZ.push_back((float)atof(std::string(line + 38, 8).c_str()));
            bb.ligXYZ.push_back((float)atof(std::string(line + 46, 8).c_str()));
            bb.ligElem.push_back(z);
            continue;
        }
        char name[5] = {0};
        memcpy(name, line + 12, 4);
        for (int i = 3; i >= 0 && name[i] == ' '; --i) name[i] = 0;
        char* n = name; while (*n == ' ') ++n;
        int slot = !strcmp(n, "N") ? 0 : !strcmp(n, "CA") ? 1 : !strcmp(n, "C") ? 2
                 : !strcmp(n, "O") ? 3 : -1;
        if (slot < 0) continue;
        char ch = line[21];
        int rnum = atoi(std::string(line + 22, 4).c_str());
        float x = atof(std::string(line + 30, 8).c_str());
        float y = atof(std::string(line + 38, 8).c_str());
        float z = atof(std::string(line + 46, 8).c_str());
        auto key = std::make_tuple(ch, rnum, line[26]);
        int at = -1;
        for (int i = (int)keys.size() - 1; i >= 0 && i >= (int)keys.size() - 4; --i)
            if (keys[i] == key) { at = i; break; }
        if (at < 0) {
            keys.push_back(key);
            coords.push_back({});
            present.push_back({false, false, false, false});
            restype.push_back(restypeIndex(line + 17));
            at = (int)keys.size() - 1;
            if (std::find(order.begin(), order.end(), ch) == order.end()) order.push_back(ch);
        }
        coords[at][slot * 3 + 0] = x; coords[at][slot * 3 + 1] = y; coords[at][slot * 3 + 2] = z;
        present[at][slot] = true;
    }
    fclose(f);
    // The reference's residue table is indexed by CA atoms. Preserve incomplete
    // backbones with CA (masked below), but do not invent residues without CA.
    for (int i = (int)keys.size() - 1; i >= 0; --i) if (!present[i][1]) {
        keys.erase(keys.begin() + i); coords.erase(coords.begin() + i);
        present.erase(present.begin() + i); restype.erase(restype.begin() + i);
    }
    bb.L = (int)keys.size();
    bb.X.resize((size_t)bb.L * 12);
    bb.R_idx.resize(bb.L); bb.chainLabel.resize(bb.L);
    bb.chainMask.resize(bb.L); bb.mask.resize(bb.L); bb.chainId.resize(bb.L);
    bb.S = restype;
    for (int i = 0; i < bb.L; ++i) {
        for (int k = 0; k < 12; ++k) bb.X[(size_t)i * 12 + k] = coords[i][k];
        bb.R_idx[i] = std::get<1>(keys[i]);
        bb.chainId[i] = std::get<0>(keys[i]);
        bb.chainLabel[i] = (int)(std::find(order.begin(), order.end(), std::get<0>(keys[i])) - order.begin());
        bb.mask[i] = (present[i][0] && present[i][1] && present[i][2] && present[i][3]) ? 1 : 0;
        bb.chainMask[i] = designChains.find(std::get<0>(keys[i])) != std::string::npos ? 1 : 0;
    }
    int repeated_number_offset = 0;
    for (int i = 0; i < bb.L; ++i) {
        if (i && std::get<1>(keys[i]) == std::get<1>(keys[i - 1])) ++repeated_number_offset;
        bb.R_idx[i] += repeated_number_offset;
    }
    bb.A = (int)bb.ligElem.size();
    return bb.L > 0;
}

inline void nearestLigand(const Backbone& bb, const std::vector<float>& cb, int M,
                          std::vector<float>& Y, std::vector<int>& Yt,
                          std::vector<float>& Ym) {
    const int L = bb.L, A = bb.A;
    Y.assign((size_t)L * M * 3, 0.f);
    Yt.assign((size_t)L * M, 0);
    Ym.assign((size_t)L * M, 0.f);
    std::vector<std::pair<float,int>> d(A);
    for (int i = 0; i < L; ++i) {
        for (int a = 0; a < A; ++a) {
            float dx = cb[(size_t)i*3+0] - bb.ligXYZ[(size_t)a*3+0];
            float dy = cb[(size_t)i*3+1] - bb.ligXYZ[(size_t)a*3+1];
            float dz = cb[(size_t)i*3+2] - bb.ligXYZ[(size_t)a*3+2];
            float l2 = dx*dx + dy*dy + dz*dz;
            float m = (float)bb.mask[i];
            d[a] = {l2 * m + (1.f - m) * 1000.f, a};
        }
        std::stable_sort(d.begin(), d.end());
        for (int m = 0; m < M && m < A; ++m) {
            int a = d[m].second;
            for (int k = 0; k < 3; ++k) Y[((size_t)i*M+m)*3+k] = bb.ligXYZ[(size_t)a*3+k];
            Yt[(size_t)i*M+m] = bb.ligElem[a];
            Ym[(size_t)i*M+m] = 1.f;
        }
    }
}

struct NaBackbone {
    std::vector<float> X;
    std::vector<float> Xm;
    std::vector<int> R_idx, chainLabel, chainMask, S, polymer;
    std::vector<float> mask;
    int L = 0;
};

inline int naAtomSlot(const char* n) {
    static const char* a[16] = {"N","CA","C","O","OP1","OP2","P","O5'","C5'","C4'",
                                "O4'","C3'","O3'","C2'","O2'","C1'"};
    for (int i = 0; i < 16; ++i) if (!strcmp(n, a[i])) return i;
    return -1;
}

inline int naRestype(const char* three, int* polymer) {
    static const char* aa[20] = {"ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
                                 "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"};
    static const char* dna[5] = {"DA","DC","DG","DT","DX"};
    static const char* rna[5] = {"A","C","G","U","RX"};
    char t[4] = {0,0,0,0};
    int k = 0;
    for (int i = 0; i < 3 && three[i]; ++i) if (three[i] != ' ') t[k++] = three[i];
    for (int i = 0; i < 20; ++i) if (!strcmp(t, aa[i])) { *polymer = 0; return i; }
    for (int i = 0; i < 5; ++i) if (!strcmp(t, dna[i])) { *polymer = 1; return 21 + i; }
    for (int i = 0; i < 5; ++i) if (!strcmp(t, rna[i])) { *polymer = 2; return 26 + i; }
    *polymer = 3;
    return 20;
}

inline bool readNaBackbone(const std::string& path, const std::string& designChains,
                           NaBackbone& bb) {
    FILE* f = fopen(path.c_str(), "r");
    if (!f) { fprintf(stderr, "cf-mpnn: cannot open %s\n", path.c_str()); return false; }
    char line[256];
    std::vector<std::pair<char,int>> keys;
    std::vector<std::array<float,48>> xyz;
    std::vector<std::array<float,16>> present;
    std::vector<int> rest, poly;
    std::vector<char> order;
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, "ATOM", 4) && strncmp(line, "HETATM", 6)) continue;
        char name[5] = {0};
        memcpy(name, line + 12, 4);
        for (int i = 3; i >= 0 && name[i] == ' '; --i) name[i] = 0;
        char* n = name; while (*n == ' ') ++n;
        int slot = naAtomSlot(n);
        if (slot < 0) continue;
        char ch = line[21];
        int rnum = atoi(std::string(line + 22, 4).c_str());
        auto key = std::make_pair(ch, rnum);
        int at = -1;
        for (int i = (int)keys.size() - 1; i >= 0 && i >= (int)keys.size() - 4; --i)
            if (keys[i] == key) { at = i; break; }
        if (at < 0) {
            keys.push_back(key);
            xyz.push_back({}); present.push_back({});
            int pt = 3;
            rest.push_back(naRestype(line + 17, &pt));
            poly.push_back(pt);
            at = (int)keys.size() - 1;
            if (std::find(order.begin(), order.end(), ch) == order.end()) order.push_back(ch);
        }
        xyz[at][slot*3+0] = (float)atof(std::string(line + 30, 8).c_str());
        xyz[at][slot*3+1] = (float)atof(std::string(line + 38, 8).c_str());
        xyz[at][slot*3+2] = (float)atof(std::string(line + 46, 8).c_str());
        present[at][slot] = 1.f;
    }
    fclose(f);
    bb.L = (int)keys.size();
    bb.X.assign((size_t)bb.L*16*3, 0.f); bb.Xm.assign((size_t)bb.L*16, 0.f);
    bb.R_idx.resize(bb.L); bb.chainLabel.resize(bb.L); bb.chainMask.resize(bb.L);
    bb.S.resize(bb.L); bb.polymer.resize(bb.L); bb.mask.assign(bb.L, 1.f);
    for (int i = 0; i < bb.L; ++i) {
        for (int k = 0; k < 48; ++k) bb.X[(size_t)i*48+k] = xyz[i][k];
        for (int k = 0; k < 16; ++k) bb.Xm[(size_t)i*16+k] = present[i][k];
        bb.R_idx[i] = keys[i].second;
        bb.chainLabel[i] = (int)(std::find(order.begin(), order.end(), keys[i].first) - order.begin());
        bb.chainMask[i] = designChains.find(keys[i].first) != std::string::npos ? 1 : 0;
        bb.S[i] = rest[i];
        bb.polymer[i] = poly[i];
    }
    return bb.L > 0;
}

}
