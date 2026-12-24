#include "../cpp/featurise/standalone_api.h"
static int unexpectedFold(int, char**) { return 99; }
int main(int argc, char** argv) {
  return lf::standalone::main("af3", argc, argv, unexpectedFold);
}
