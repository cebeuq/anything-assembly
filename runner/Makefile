CC ?= cc
CFLAGS ?= -O3
WARN = -std=c11 -Wall -Wextra -Werror
LDLIBS = -ldl -lpthread -lm
HEADERS = aasm_abi.h cuda_min.h aasm_exec_internal.h

.PHONY: all check-syntax clean
all: libaasm.so aasm_run

libaasm.so: libaasm.c $(HEADERS)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -shared -fPIC $(LDFLAGS) -o $@ libaasm.c $(LDLIBS)

aasm_run: aasm_run.c libaasm.c $(HEADERS)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) $(LDFLAGS) -o $@ aasm_run.c libaasm.c $(LDLIBS)

check-syntax:
	$(CC) $(CPPFLAGS) $(WARN) -fsyntax-only libaasm.c aasm_run.c

clean:
	$(RM) libaasm.so aasm_run
