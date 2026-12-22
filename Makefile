CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -fopenmp
PYTHON ?= python

.PHONY: build test audit
build: build/forge.so

# Simultaneous first-use builds must never load a partially linked .so.
build/forge.so: native/*.cpp native/*.h Makefile
	@mkdir -p build
	@set -e; tmp="$@.$$$$"; trap 'rm -f "$$tmp"' EXIT; \
	$(CXX) $(CXXFLAGS) -fPIC -shared native/*.cpp -o "$$tmp"; mv "$$tmp" "$@"

test: build/forge.so
	$(PYTHON) -m unittest discover -v -s tests

audit: build/forge.so
	$(PYTHON) -m forge score --config config/woman.json --out runs/audit --ss 3 --require 98

# Rebuild the deliverables into a fresh working directory by default.
A_OUT ?= runs/milestone-a
FORGE = $(PYTHON) -m forge
.PHONY: milestone-a
milestone-a: build/forge.so
	$(FORGE) score --config config/woman.json --ss 3 --require 98 --out $(A_OUT)/audit
	$(FORGE) export --name woman --config config/woman.json --format both --check --out $(A_OUT)/model
	$(FORGE) hero --size 1600x2400 --ss 3 --shadow 3072 --out $(A_OUT)/hero.png
	$(FORGE) batch config/portraits.json --ss 3 --out $(A_OUT)/poses --sheet $(A_OUT)/expressions.png
	$(FORGE) turntable --config config/woman.json --duo --size 1920x1080 --seconds 8 --fps 30 --ss 2 --shadow 2048 --sheet $(A_OUT)/orbit.png --out $(A_OUT)/turntable.mp4
	$(FORGE) verify $(A_OUT)/model/woman.obj $(A_OUT)/model/woman.gltf $(A_OUT)/turntable.mp4
