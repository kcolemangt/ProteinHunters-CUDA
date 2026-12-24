// CPU-only: g++ -std=c++17 mpnn/test_pdb.cpp -o /tmp/test-mpnn-pdb
#include "src/pdb.cuh"
#include <cassert>
#include <fstream>
#include <unistd.h>

static std::string atom(const char* record, int serial, const char* name,
                        char alternate, const char* residue, int number,
                        char insertion, float x, float occupancy) {
    char line[128];
    snprintf(line, sizeof line, "%-6s%5d %4s%c%3s A%4d%c   %8.3f%8.3f%8.3f%6.2f%6.2f          %2s\n",
             record, serial, name, alternate, residue, number, insertion,
             x, 0.f, 0.f, occupancy, 0.f, "C");
    return line;
}

int main() {
    const std::string path = "/tmp/cf-mpnn-pdb-test-" + std::to_string(getpid());
    {
        std::ofstream file(path);
        int serial = 1;
        const char* names[] = {"N", "CA", "C", "O"};
        for (int residue = 0; residue < 2; ++residue)
            for (int slot = 0; slot < 4; ++slot)
                file << atom(residue ? "HETATM" : "ATOM", serial++, names[slot], ' ',
                             residue ? "MSE" : "GLY", 1, residue ? 'A' : ' ', 10.f * residue + slot, 1.f);
        file << atom("ATOM", serial++, "CA", 'B', "GLY", 1, ' ', 100.f, 1.f);
        file << atom("ATOM", serial++, "CA", 'A', "GLY", 2, ' ', 200.f, 0.f);
        file << "ENDMDL\n" << atom("ATOM", serial++, "CA", ' ', "GLY", 3, ' ', 300.f, 1.f);
    }
    mpnn::Backbone backbone;
    assert(mpnn::readBackbone(path, "A", backbone));
    assert(backbone.L == 2 && backbone.A == 0);
    assert(backbone.S[0] == 5 && backbone.S[1] == 20);
    assert(backbone.R_idx[0] == 1 && backbone.R_idx[1] == 2);
    assert(backbone.mask[0] == 1 && backbone.mask[1] == 1);
    assert(backbone.X[3] == 1.f);
    for (const std::vector<int>& values : {std::vector<int>{2,0,1}, {0,1}, {0,1,2,3}, {0,1,1}, {-1,0,1}, {0,1,3}}) {
        {std::ofstream file(path, std::ios::binary); file.write(reinterpret_cast<const char*>(values.data()), values.size()*sizeof(int));}
        std::vector<int> order;
        assert(mpnn::readDecodingOrder(path, 3, order) == (values == std::vector<int>{2,0,1}));
    }
    {std::ofstream file(path); file << atom("HETATM", 1, "C1", ' ', "LIG", 1, ' ', 0.f, 1.f).substr(0, 60) << '\n';}
    mpnn::Backbone truncated;
    assert(!mpnn::readBackbone(path, "A", truncated));
    unlink(path.c_str());
    return 0;
}
