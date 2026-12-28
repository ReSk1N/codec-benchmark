cmake_minimum_required(VERSION 3.16)
project(codec_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(PYBIND11_FINDPYTHON ON)

find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_codec_cpp entropy_cpp.cpp)

if(MSVC)
    target_compile_options(_codec_cpp PRIVATE /O2 /W4)
else()
    target_compile_options(_codec_cpp PRIVATE -O3 -Wall -Wextra)
endif()

# Copy compiled extension into codec/ so `from . import _codec_cpp` works out of the box.
add_custom_command(TARGET _codec_cpp POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_FILE:_codec_cpp>
        "${CMAKE_CURRENT_SOURCE_DIR}/../codec/$<TARGET_FILE_NAME:_codec_cpp>"
)
