CXX ?= g++
WINCXX ?= x86_64-w64-mingw32-g++
ARCH ?= -march=native
COMMON = -std=c++20 -O3 -DNDEBUG -pthread
MAIN = src/wing/main.cpp
SRC = $(MAIN) $(wildcard src/wing/*.hpp src/lab/*/*/*.hpp)

.PHONY: all windows linux-static check
all: bin/wing

bin/wing: $(SRC)
	mkdir -p bin
	$(CXX) $(COMMON) $(ARCH) $(MAIN) -o $@

linux-static: bin/wing-linux-x64
bin/wing-linux-x64: $(SRC)
	mkdir -p bin
	$(CXX) $(COMMON) -march=x86-64-v3 -static -s $(MAIN) -o $@

windows: bin/wing.exe
bin/wing.exe: $(SRC)
	mkdir -p bin
	$(WINCXX) $(COMMON) -march=x86-64-v3 -static -s -Wl,--stack,67108864 -Wl,--no-insert-timestamp $(MAIN) -o $@

check: bin/wing
	python3 verify.py bin/wing
