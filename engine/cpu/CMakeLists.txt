cmake_minimum_required(VERSION 3.24)
project(FornaceVoiceCPU LANGUAGES CXX)

# Isolated build of the same producer ABI. Do not select Homebrew's Metal MLX.
if(NOT IS_ABSOLUTE "${MLX_CPU_PREFIX}")
  message(FATAL_ERROR "Set MLX_CPU_PREFIX to the absolute CPU-only MLX installation prefix")
endif()
find_package(MLX 0.32.4 EXACT CONFIG REQUIRED PATHS "${MLX_CPU_PREFIX}" NO_DEFAULT_PATH)
if(MLX_BUILD_METAL OR MLX_BUILD_CUDA)
  message(FATAL_ERROR "This target requires CPU-only MLX")
endif()
set(engine "${CMAKE_CURRENT_LIST_DIR}/..")
file(GLOB sources CONFIGURE_DEPENDS "${engine}/src/*.cpp" "${engine}/src/common/*.cpp"
     "${engine}/src/model/*.cpp" "${engine}/src/text/*.cpp" "${engine}/src/duplex/*.cpp")
add_library(fornace_voice SHARED ${sources})
target_compile_features(fornace_voice PRIVATE cxx_std_20)
target_compile_definitions(fornace_voice PRIVATE FORNACE_VOICE_CPU_ONLY=1)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
  # Baseline armv8.5-a (Apple M1+ safe: NEON + DotProd + FP16; ZERO unguarded BF16/I8MM/SME/SME2).
  target_compile_options(fornace_voice PRIVATE -O3 -march=armv8.5-a)
  # Isolated FEAT_BF16 TU (M2+, runtime-guarded by fornace_voice::cpu_caps::has_bf16()).
  set_source_files_properties(
    "${engine}/src/model/bf16_neon_kernels.cpp"
    PROPERTIES COMPILE_OPTIONS "-march=armv8.6-a+bf16"
  )
  # Isolated SME/SME2 TUs (M4/M5, runtime-guarded by fornace_voice::cpu_caps::has_sme()/has_sme2()).
  set_source_files_properties(
    "${engine}/src/model/sme_dispatch_kernels.cpp"
    "${engine}/src/model/vae_native_step.cpp"
    "${engine}/src/model/vae_ffn_cpu.cpp"
    PROPERTIES COMPILE_OPTIONS "-march=armv8.6-a+bf16+sme+sme2"
  )
endif()
target_include_directories(fornace_voice PUBLIC "${engine}/include" PRIVATE "${engine}/src" "${engine}/third_party")
target_link_libraries(fornace_voice PRIVATE mlx "-framework Accelerate" "-framework CoreFoundation")
