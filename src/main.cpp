#include <cstdio>

int main(int argc, char** argv) {
    std::printf("edge_vision_runner: edge AI video inference pipeline\n");
    for (int i = 1; i < argc; ++i) {
        std::printf("arg[%d]: %s\n", i, argv[i]);
    }
    return 0;
}
