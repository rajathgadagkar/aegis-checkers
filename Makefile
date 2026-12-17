CXX      := g++
NATIVE   ?= 1
LTO      ?= 1
UNAME_M  := $(shell uname -m)

ARCH_FLAGS :=
ifeq ($(NATIVE),1)
  ifeq ($(UNAME_M),arm64)
    ARCH_FLAGS := -mcpu=native
  else ifeq ($(UNAME_M),aarch64)
    ARCH_FLAGS := -mcpu=native
  else
    ARCH_FLAGS := -march=native
  endif
endif

LTO_FLAGS :=
ifeq ($(LTO),1)
  LTO_FLAGS := -flto=auto
endif

CXXFLAGS := -std=c++17 -O3 $(ARCH_FLAGS) $(LTO_FLAGS) -pthread -Wall -Wextra -Wpedantic -Iinclude
LDFLAGS  := $(LTO_FLAGS) -pthread

TARGET      := aegis-checkers
TEST_BIN    := aegis-tests
TBGEN_BIN   := aegis-tbgen
TRAINER_BIN := aegis-nnue-trainer

CORE_SRCS := \
	src/bitboard.cpp \
	src/zobrist.cpp \
	src/board.cpp \
	src/movegen.cpp \
	src/tb.cpp \
	src/book.cpp \
	src/eval.cpp \
	src/nnue.cpp \
	src/tt.cpp \
	src/solver.cpp \
	src/search.cpp \
	src/uci.cpp

HEADERS := $(wildcard include/*.hpp)

.PHONY: all pgo test bench tbgen nnue-trainer wasm clean

all: $(TARGET)

EMXX ?= $(shell command -v em++ 2>/dev/null || echo $(HOME)/.emsdk/upstream/emscripten/em++)
WASM_FLAGS := -std=c++17 -O3 -msimd128 -Wall -Wextra -Wpedantic -Iinclude \
	-sMODULARIZE=1 -sEXPORT_NAME=AegisCheckersWasm \
	-sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=67108864 -sTOTAL_STACK=4194304 \
	-sENVIRONMENT=web,worker,node \
	-sEXPORTED_RUNTIME_METHODS=ccall,cwrap,FS,UTF8ToString \
	-sNO_EXIT_RUNTIME=1

wasm: $(CORE_SRCS) $(HEADERS) src/wasm_entry.cpp
	@if ! command -v "$(EMXX)" >/dev/null 2>&1 && [ ! -x "$(EMXX)" ]; then \
		echo "Error: Emscripten (em++) not found."; exit 1; \
	fi
	$(EMXX) $(WASM_FLAGS) -o docs/aegis-wasm.js $(CORE_SRCS) src/wasm_entry.cpp
	@if [ -f networks/aegis-ck-v4.nnue ]; then cp networks/aegis-ck-v4.nnue docs/aegis-ck-v4.nnue; fi
	@if [ -f networks/aegis-ck-v3.nnue ]; then cp networks/aegis-ck-v3.nnue docs/aegis-ck-v3.nnue; fi
	@if [ -f networks/aegis-ck-v2.nnue ]; then cp networks/aegis-ck-v2.nnue docs/aegis-ck-v2.nnue; fi
	@if [ -f networks/aegis-ck-v1.nnue ]; then cp networks/aegis-ck-v1.nnue docs/aegis-ck-v1.nnue; fi
	@if [ -f tablebases/aegis-4pc.tb ]; then cp tablebases/aegis-4pc.tb docs/aegis-4pc.tb; fi
	@ls -lh docs/aegis-wasm.js docs/aegis-wasm.wasm

$(TARGET): $(CORE_SRCS) $(HEADERS) src/main.cpp
	$(CXX) $(CXXFLAGS) -o $@ $(CORE_SRCS) src/main.cpp $(LDFLAGS)

pgo: $(CORE_SRCS) $(HEADERS) src/main.cpp
	@if $(CXX) --version 2>&1 | grep -qi clang; then \
		$(CXX) $(CXXFLAGS) -fprofile-instr-generate -o $(TARGET) $(CORE_SRCS) src/main.cpp $(LDFLAGS) && \
		LLVM_PROFILE_FILE="aegis.profraw" ./$(TARGET) bench 10 > /dev/null && \
		(xcrun llvm-profdata merge -output=aegis.profdata aegis.profraw 2>/dev/null || llvm-profdata merge -output=aegis.profdata aegis.profraw) && \
		$(CXX) $(CXXFLAGS) -fprofile-instr-use=aegis.profdata -o $(TARGET) $(CORE_SRCS) src/main.cpp $(LDFLAGS) && \
		rm -f aegis.profraw aegis.profdata; \
	else \
		$(CXX) $(CXXFLAGS) -fprofile-generate -o $(TARGET) $(CORE_SRCS) src/main.cpp $(LDFLAGS) && \
		./$(TARGET) bench 10 > /dev/null && \
		$(CXX) $(CXXFLAGS) -fprofile-use -o $(TARGET) $(CORE_SRCS) src/main.cpp $(LDFLAGS) && \
		rm -f *.gcda *.gcno; \
	fi

$(TEST_BIN): $(CORE_SRCS) $(HEADERS) tests/test_engine.cpp
	$(CXX) $(CXXFLAGS) -o $@ $(CORE_SRCS) tests/test_engine.cpp $(LDFLAGS)

$(TBGEN_BIN): src/bitboard.cpp src/zobrist.cpp src/board.cpp src/movegen.cpp src/tb.cpp $(HEADERS) tools/tb_gen.cpp
	$(CXX) $(CXXFLAGS) -o $@ src/bitboard.cpp src/zobrist.cpp src/board.cpp src/movegen.cpp src/tb.cpp tools/tb_gen.cpp $(LDFLAGS)

$(TRAINER_BIN): $(CORE_SRCS) $(HEADERS) tools/nnue_trainer.cpp
	$(CXX) $(CXXFLAGS) -o $@ $(CORE_SRCS) tools/nnue_trainer.cpp $(LDFLAGS)

test: $(TEST_BIN)
	./$(TEST_BIN)

bench: $(TARGET)
	./$(TARGET) bench

tbgen: $(TBGEN_BIN)

nnue-trainer: $(TRAINER_BIN)

clean:
	rm -f $(TARGET) $(TEST_BIN) $(TBGEN_BIN) $(TRAINER_BIN) aegis.profraw aegis.profdata *.gcda *.gcno
