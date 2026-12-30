PREFIX ?= /usr/local
BIN    := mri

.PHONY: all check lint test build install clean bench

all: check lint test build

check:
	blood check .

lint:
	blood lint .

test:
	blood test --engine native .

build:
	blood build --release --lto=full -o ./$(BIN)

bench: build
	./bench/benchmark.sh "$(SAFETENSORS_SRC)" "$(LLAMA_CPP_SRC)"

install: build
	install -d $(PREFIX)/bin
	install -m 755 ./$(BIN) $(PREFIX)/bin/$(BIN)

clean:
	rm -f ./$(BIN)
