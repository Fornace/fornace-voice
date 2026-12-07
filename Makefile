# The engine sources live in engine/ (include, src, tools, tests, third_party); build/ stays at the repo root and
# mirrors engine/ below build/obj/ (engine/src/engine.cpp -> build/obj/src/engine.o).
MACOSX_DEPLOYMENT_TARGET ?= 27.0
export MACOSX_DEPLOYMENT_TARGET

E        := engine
CXX      := clang++
CXXFLAGS ?= -std=c++20 -O3 -march=armv8.5-a -Wall -Wextra
CPPFLAGS := -isystem /opt/homebrew/include -isystem $(E)/third_party -I$(E)/include -I$(E)/src -MMD -MP
LDFLAGS  ?= -L/opt/homebrew/lib -Wl,-rpath,/opt/homebrew/lib
LDLIBS   := -lmlx -framework Metal -framework Foundation -framework CoreFoundation -framework Accelerate

LIB      := build/libfornace_voice.dylib
LIB_SRC  := $(wildcard $(E)/src/*.cpp $(E)/src/common/*.cpp $(E)/src/text/*.cpp $(E)/src/model/*.cpp $(E)/src/duplex/*.cpp)
LIB_OBJ  := $(LIB_SRC:$(E)/%.cpp=build/obj/%.o)
LINK_LIB := -Lbuild -Wl,-rpath,@loader_path -Wl,-rpath,@loader_path/../lib -lfornace_voice $(LDFLAGS) $(LDLIBS)

TOOLS := build/fornace_voice build/fornace_voice_cli build/fornace_voice_showcase build/fornace_voice_encode build/fornace_voice_reproject build/fornace_haru_bridge
TESTS := build/test_llm build/test_flow build/test_vae build/test_stream_vae build/test_duplex build/test_frontier_bridges build/test_talk_audio_native
ENCODE_OBJ := $(patsubst $(E)/%.cpp,build/obj/%.o,$(wildcard $(E)/tools/encode/*.cpp))
ALL_OBJ := $(LIB_OBJ) $(ENCODE_OBJ) \
           $(patsubst $(E)/%.cpp,build/obj/%.o,$(wildcard $(E)/tools/*.cpp $(E)/tests/*.cpp))

# Test inputs (model, duplex heads, MLX reference probes); override from the environment.
FORNACE_VOICE_MODEL_DIR      ?= $(HOME)/Models/fornace-voice-current
FORNACE_VOICE_DUPLEX_DIR     ?= $(HOME)/Models/fornace-voice-duplex-current
FORNACE_VOICE_ORACLE         ?= $(HOME)/works/artifacts/fornace-voice/probes/oracle.safetensors
FORNACE_VOICE_ENCODER_ORACLE ?= $(HOME)/works/artifacts/fornace-voice/oracle/oracle_encoder_probes.safetensors
export FORNACE_VOICE_MODEL_DIR FORNACE_VOICE_DUPLEX_DIR FORNACE_VOICE_ORACLE FORNACE_VOICE_ENCODER_ORACLE

all: $(LIB) $(TOOLS)

build/obj/src/model/bf16_neon_kernels.o: $(E)/src/model/bf16_neon_kernels.cpp
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -march=armv8.6-a+bf16 -c $< -o $@

build/obj/src/model/sme_dispatch_kernels.o build/obj/src/model/vae_native_step.o build/obj/src/model/vae_ffn_cpu.o: build/obj/%.o: $(E)/%.cpp
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -march=armv8.6-a+bf16+sme+sme2 -c $< -o $@

build/obj/%.o: $(E)/%.cpp
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

# Engine: the fv_* and fvd_* C ABI (engine/include/fornace_voice.h, engine/include/fornace_voice_duplex.h).
$(LIB): $(LIB_OBJ)
	$(CXX) $(CXXFLAGS) -dynamiclib -install_name @rpath/libfornace_voice.dylib $^ $(LDFLAGS) $(LDLIBS) -o $@

# The product command: fornace-voice say | voices | doctor (installed beside its model by fornace-models).
build/fornace_voice: build/obj/tools/fornace_voice.o $(LIB)
	$(CXX) $(CXXFLAGS) $< $(LINK_LIB) -o $@

build/fornace_voice_cli: build/obj/tools/cli.o $(LIB)
	$(CXX) $(CXXFLAGS) $< $(LINK_LIB) -o $@

build/fornace_voice_showcase: build/obj/tools/showcase.o $(LIB)
	$(CXX) $(CXXFLAGS) $< $(LINK_LIB) -o $@

# Corpus features: AudioVAE latents, prompt rows, CAMPPlus speaker embeddings and
# spk_head projections. ONNX Runtime is loaded at run time (--ort-lib), never linked.
build/fornace_voice_encode: $(ENCODE_OBJ) $(LIB)
	$(CXX) $(CXXFLAGS) $(ENCODE_OBJ) $(LINK_LIB) -o $@

# Voice cache of a fine-tuned checkpoint, rebuilt through its own spk_head and linear_proj_audio.
build/fornace_voice_reproject: build/obj/tools/voice_reproject.o $(LIB)
	$(CXX) $(CXXFLAGS) $< $(LINK_LIB) -o $@

# Speaker-safe 48 kHz AEC -> Haru-4B INT8 Unix socket bridge + Duopra + H3 V3-CLEAN lock-step.
build/fornace_haru_bridge: build/obj/tools/fornace_haru_bridge.o $(LIB)
	$(CXX) $(CXXFLAGS) $< $(LINK_LIB) -o $@

build/test_%: build/obj/tests/test_%.o $(LIB)
	$(CXX) $(CXXFLAGS) $< $(LINK_LIB) -o $@

# Runs every test against $(FORNACE_VOICE_MODEL_DIR) and the reference probes; fails if any fails.
test: $(TESTS)
	@status=0; for t in $(TESTS); do echo "== $$t"; ./$$t || status=1; done; exit $$status

FORNACE_VOICE_RELEASE ?= $(shell readlink -f $(HOME)/Models/fornace-voice-current 2>/dev/null || echo $(HOME)/Models/fornace-voice-current)

install-release: all
	@dst="$(FORNACE_VOICE_RELEASE)"; \
	echo "Installing self-contained binaries & dylib into $$dst"; \
	cp -f build/libfornace_voice.dylib "$$dst/lib/libfornace_voice.dylib"; \
	cp -f build/fornace_voice "$$dst/bin/fornace-voice"; \
	cp -f build/fornace_haru_bridge "$$dst/bin/fornace_haru_bridge"; \
	cp -f build/fornace_voice_cli "$$dst/bin/fornace_voice_cli"; \
	cp -f build/fornace_voice_encode "$$dst/bin/fornace_voice_encode"; \
	cp -f build/fornace_voice_reproject "$$dst/bin/fornace_voice_reproject"; \
	cp -f engine/include/fornace_voice.h "$$dst/include/fornace_voice.h"; \
	cp -f engine/include/fornace_voice_bridge.h "$$dst/include/fornace_voice_bridge.h"; \
	cp -f engine/include/fornace_voice_duplex.h "$$dst/include/fornace_voice_duplex.h"; \
	install_name_tool -id @rpath/libfornace_voice.dylib "$$dst/lib/libfornace_voice.dylib"; \
	install_name_tool -change /opt/homebrew/opt/mlx/lib/libmlx.dylib @loader_path/libmlx.dylib "$$dst/lib/libfornace_voice.dylib"; \
	codesign -f -s - "$$dst/lib/libfornace_voice.dylib"; \
	for b in fornace-voice fornace_haru_bridge fornace_voice_cli fornace_voice_encode fornace_voice_reproject; do \
	  install_name_tool -add_rpath @executable_path/../lib "$$dst/bin/$$b" 2>/dev/null || true; \
	  install_name_tool -change /opt/homebrew/opt/mlx/lib/libmlx.dylib @rpath/libmlx.dylib "$$dst/bin/$$b"; \
	  codesign -f -s - "$$dst/bin/$$b"; \
	done; \
	if otool -L "$$dst/lib/libfornace_voice.dylib" "$$dst/bin/fornace-voice" "$$dst/bin/fornace_haru_bridge" | grep -q "/opt/homebrew/"; then \
	  echo "ERROR: /opt/homebrew/ reference still present in installed release" >&2; exit 1; \
	fi

clean:
	rm -rf build

-include $(ALL_OBJ:.o=.d)

.PHONY: all test install-release clean
