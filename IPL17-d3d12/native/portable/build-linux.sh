#!/bin/sh
set -eu
cd "$(dirname "$0")"
work=..
g++ -std=c++17 -O3 -pthread -DIPL_VULKAN -DIPL_PORTABLE_OPT -I"$work/build/vk" -I"$work/build" \
    -I../../vulkan/include \
    -I../../../IPL15-baseline/official/LIC-HPCM/src/entropy_models/entropy_coders/unbounded_rans/third_party/ryg_rans \
    ../main.cpp -o "$work/build/ipl17-vk-linux" -l:libvulkan.so.1 -l:libcrypto.so.3
