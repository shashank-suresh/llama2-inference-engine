cmake_minimum_required(VERSION 3.25)
project(llama2_inference_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(llama2
  src/main.cpp
)

target_compile_options(llama2 PRIVATE
  -Wall -Wextra -Wpedantic
  $<$<CONFIG:Release>:-O3 -march=native>
)
