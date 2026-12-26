#include <iostream>
#include <thread>

#include "neurox/version.hpp"

int main() {
    std::cout << "NeuroX v" << neurox::version() << "\n";
    std::cout << "C++ standard : " << __cplusplus << "\n";
    std::cout << "Pointer bits : " << sizeof(void*) * 8 << "\n";
    std::cout << "HW threads   : " << std::thread::hardware_concurrency() << "\n";
    return 0;
}
