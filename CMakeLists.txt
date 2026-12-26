cmake_minimum_required(VERSION 3.16)
project(NeuroX VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Library: all the real code lives here
add_library(neurox src/version.cpp)
target_include_directories(neurox PUBLIC include)
target_compile_options(neurox PRIVATE -Wall -Wextra -Wpedantic)

# Executable: uses the library
add_executable(neurox_hello examples/hello.cpp)
target_link_libraries(neurox_hello PRIVATE neurox)
target_compile_options(neurox_hello PRIVATE -Wall -Wextra -Wpedantic)
