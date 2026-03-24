CC      := mpicc
CFLAGS  := -O2 -Wall -Wextra -Wpedantic -std=c11
LDFLAGS := -lm
TARGET  := poisson_mpi
SRC     := src/main.c src/compute.c
INC     := -Iinclude

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(SRC) include/compute.h
	$(CC) $(CFLAGS) $(INC) $(SRC) $(LDFLAGS) -o $(TARGET)

run: $(TARGET)
	mpirun -n 4 ./$(TARGET) 64 64 20000 1e-6

clean:
	rm -f $(TARGET)
