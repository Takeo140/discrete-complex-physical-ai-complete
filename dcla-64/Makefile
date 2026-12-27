CC ?= gcc
CFLAGS ?= -O2 -Wall -Wextra -std=c99

.PHONY: test bench clean

bench: bench_dcla64
	./bench_dcla64

bench_dcla64: bench_dcla64.c dcla_ai_64bit.h
	$(CC) $(CFLAGS) bench_dcla64.c -o bench_dcla64

test:
	python3 -m unittest test_dcla_ai_64bit -v

clean:
	rm -f bench_dcla64
