cmake_minimum_required(VERSION 3.16)
project(xavier12_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(xavier12_cpp main.cpp)
target_compile_options(xavier12_cpp PRIVATE -O3 -march=native -DNDEBUG)

add_library(xavier12_cpp_shared SHARED capi.cpp)
set_target_properties(xavier12_cpp_shared PROPERTIES OUTPUT_NAME "xavier12_cpp")
target_compile_options(xavier12_cpp_shared PRIVATE -O3 -march=native -DNDEBUG)
