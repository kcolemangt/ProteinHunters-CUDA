#pragma once
#include <cerrno>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>

namespace lf::standalone {
inline void retainPreparedInput(const std::string& source, const std::string& destination) {
  if (destination.empty()) return;
  for (const char* name : {"model.idx", "model.bin"}) {
    std::ifstream input(source + "/" + name, std::ios::binary);
    if (!input) throw std::runtime_error("missing prepared input: " + source + "/" + name);
  }
  if (mkdir(destination.c_str(), 0700) != 0)
    throw std::runtime_error("cannot create new saved input directory " + destination + ": " + std::strerror(errno));
  for (const char* name : {"model.idx", "model.bin", "template.pdb", "pdb.template", "components.txt"}) {
    std::ifstream input(source + "/" + name, std::ios::binary);
    if (!input) continue;
    std::ofstream output(destination + "/" + name, std::ios::binary);
    if (input.peek() != std::char_traits<char>::eof()) output << input.rdbuf();
    output.flush();
    if (input.bad() || !output) throw std::runtime_error("cannot retain prepared input: " + std::string(name));
  }
}
}
