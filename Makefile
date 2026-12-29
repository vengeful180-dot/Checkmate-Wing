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

# Hunter is the 7M track. The original Wing targets above stay available.
HUNTER_MAIN = src/hunter/main.cpp
HUNTER_SRC = $(HUNTER_MAIN) $(wildcard src/hunter/*.hpp src/lab/*/*/*.hpp)

.PHONY: hunter hunter-linux hunter-windows check-hunter
hunter: bin/hunter
bin/hunter: $(HUNTER_SRC)
	mkdir -p bin
	$(CXX) $(COMMON) $(ARCH) $(HUNTER_MAIN) -o $@

hunter-linux: bin/hunter-linux-x64
bin/hunter-linux-x64: $(HUNTER_SRC)
	mkdir -p bin
	$(CXX) $(COMMON) -march=x86-64-v3 -static -s $(HUNTER_MAIN) -o $@

hunter-windows: bin/hunter.exe
bin/hunter.exe: $(HUNTER_SRC)
	mkdir -p bin
	$(WINCXX) $(COMMON) -march=x86-64-v3 -static -s -Wl,--stack,67108864 -Wl,--no-insert-timestamp $(HUNTER_MAIN) -o $@

check-hunter: bin/hunter
	python3 verify_hunter.py bin/hunter

# Wing Wild Hunter, including the branch forecast and quiet ordering head.
WILD_MAIN = src/wild-hunter/main.cpp
WILD_SRC = $(WILD_MAIN) $(wildcard src/wild-hunter/*.hpp src/lab/*/*/*.hpp)

.PHONY: wild-hunter wild-hunter-linux wild-hunter-windows check-wild-hunter
wild-hunter: bin/wild-hunter
bin/wild-hunter: $(WILD_SRC)
	mkdir -p bin
	$(CXX) $(COMMON) $(ARCH) $(WILD_MAIN) -o $@

wild-hunter-linux: bin/wild-hunter-linux-x64
bin/wild-hunter-linux-x64: $(WILD_SRC)
	mkdir -p bin
	$(CXX) $(COMMON) -march=x86-64-v3 -static -s $(WILD_MAIN) -o $@

wild-hunter-windows: bin/wild-hunter.exe
bin/wild-hunter.exe: $(WILD_SRC)
	mkdir -p bin
	$(WINCXX) $(COMMON) -march=x86-64-v3 -static -s -Wl,--stack,67108864 -Wl,--no-insert-timestamp $(WILD_MAIN) -o $@

check-wild-hunter: bin/wild-hunter
	python3 verify_wild_hunter.py bin/wild-hunter

# Wing Veil. Explicit fused operations in the guide match the tested engine.
VEIL_MAIN = src/veil/main.cpp
VEIL_SRC = $(VEIL_MAIN) $(wildcard src/veil/*.hpp src/lab/*/*/*.hpp)

.PHONY: veil veil-linux veil-windows check-veil
veil: bin/veil
bin/veil: $(VEIL_SRC)
	mkdir -p bin
	$(CXX) $(COMMON) -ffp-contract=off $(ARCH) $(VEIL_MAIN) -o $@

veil-linux: bin/veil-linux-x64
bin/veil-linux-x64: $(VEIL_SRC)
	mkdir -p bin
	$(CXX) $(COMMON) -ffp-contract=off -march=x86-64-v3 -static -s $(VEIL_MAIN) -o $@

veil-windows: bin/veil.exe
bin/veil.exe: $(VEIL_SRC)
	mkdir -p bin
	$(WINCXX) $(COMMON) -ffp-contract=off -march=x86-64-v3 -static -s -Wl,--stack,67108864 -Wl,--no-insert-timestamp $(VEIL_MAIN) -o $@

check-veil: bin/veil
	python3 verify_veil.py bin/veil

# Cinder shares Veil’s search and network reader. Only the default weights and name differ.
CINDER_MAIN = src/cinder/main.cpp
CINDER_SRC = $(CINDER_MAIN) $(wildcard src/veil/*.hpp src/lab/*/*/*.hpp)

.PHONY: cinder cinder-linux cinder-windows check-cinder
cinder: bin/cinder
bin/cinder: $(CINDER_SRC)
	mkdir -p bin
	$(CXX) $(COMMON) -ffp-contract=off $(ARCH) $(CINDER_MAIN) -o $@

cinder-linux: bin/cinder-linux-x64
bin/cinder-linux-x64: $(CINDER_SRC)
	mkdir -p bin
	$(CXX) $(COMMON) -ffp-contract=off -march=x86-64-v3 -static -s $(CINDER_MAIN) -o $@

cinder-windows: bin/cinder.exe
bin/cinder.exe: $(CINDER_SRC)
	mkdir -p bin
	$(WINCXX) $(COMMON) -ffp-contract=off -march=x86-64-v3 -static -s -Wl,--stack,67108864 -Wl,--no-insert-timestamp $(CINDER_MAIN) -o $@

check-cinder: bin/cinder
	python3 verify_cinder.py bin/cinder

# Wild Hunter 2.0 uses its own search and evaluator.
WILD2_MAIN = src/wild-hunter-2/main.cpp
WILD2_SRC = $(WILD2_MAIN) $(wildcard src/wild-hunter-2/*.hpp src/lab/*/*/*.hpp)

.PHONY: wild-hunter-2 wild-hunter-2-linux wild-hunter-2-windows check-wild-hunter-2
wild-hunter-2: bin/wild-hunter-2
bin/wild-hunter-2: $(WILD2_SRC)
	mkdir -p bin
	$(CXX) $(COMMON) -ffp-contract=off $(ARCH) $(WILD2_MAIN) -o $@

wild-hunter-2-linux: bin/wild-hunter-2-linux-x64
bin/wild-hunter-2-linux-x64: $(WILD2_SRC)
	mkdir -p bin
	$(CXX) $(COMMON) -ffp-contract=off -march=x86-64-v3 -static -s $(WILD2_MAIN) -o $@

wild-hunter-2-windows: bin/wild-hunter-2.exe
bin/wild-hunter-2.exe: $(WILD2_SRC)
	mkdir -p bin
	$(WINCXX) $(COMMON) -ffp-contract=off -march=x86-64-v3 -static -s -Wl,--stack,67108864 -Wl,--no-insert-timestamp $(WILD2_MAIN) -o $@

check-wild-hunter-2: bin/wild-hunter-2
	python3 verify_wild_hunter_2.py bin/wild-hunter-2
