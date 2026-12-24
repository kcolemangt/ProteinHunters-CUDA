#include "../cpp/featurise/retained_input.h"
#include <cassert>
#include <fstream>
#include <unistd.h>

static std::string read(const std::string& path) {
  std::ifstream stream(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(stream), {});
}
int main() {
  char pattern[] = "/tmp/cf-retained-input-XXXXXX";
  char* created = mkdtemp(pattern); assert(created);
  const std::string root = created, source = root + "/source", saved = root + "/saved";
  assert(mkdir(source.c_str(), 0700) == 0);
  { std::ofstream f(source + "/model.idx"); f << "i value 0 1\n"; }
  { std::ofstream f(source + "/model.bin", std::ios::binary); f.write("\0\1\0\2", 4); }
  { std::ofstream f(source + "/components.txt"); }
  lf::standalone::retainPreparedInput(source, "");
  assert(access(saved.c_str(), F_OK) != 0);
  lf::standalone::retainPreparedInput(source, saved);
  for (const char* name : {"model.idx", "model.bin", "components.txt"})
    assert(read(source + "/" + name) == read(saved + "/" + name));
  bool rejected = false;
  try { lf::standalone::retainPreparedInput(source, saved); } catch (const std::exception&) { rejected = true; }
  assert(rejected);
  const std::string link = root + "/link";
  assert(symlink(saved.c_str(), link.c_str()) == 0);
  rejected = false;
  try { lf::standalone::retainPreparedInput(source, link); } catch (const std::exception&) { rejected = true; }
  assert(rejected);
  unlink(link.c_str());
  for (const std::string& dir : {source, saved}) {
    for (const char* name : {"model.idx", "model.bin", "components.txt"}) unlink((dir + "/" + name).c_str());
    assert(rmdir(dir.c_str()) == 0);
  }
  assert(rmdir(root.c_str()) == 0);
}
