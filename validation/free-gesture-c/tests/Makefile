CC = gcc
CFLAGS = -Wall -Wextra -g -I../Appli/Core/Inc

SRC = ../Appli/Core/Src/gesture_core

.PHONY: all clean test

all: test_landmarks test_recognizer test_recorder test_golden

test_landmarks: test_landmarks.c test.h $(SRC)/landmarks.c
	$(CC) $(CFLAGS) -o $@ test_landmarks.c $(SRC)/landmarks.c -lm

test_recognizer: test_recognizer.c test.h $(SRC)/landmarks.c $(SRC)/recognizer.c
	$(CC) $(CFLAGS) -o $@ test_recognizer.c $(SRC)/landmarks.c $(SRC)/recognizer.c -lm

test_recorder: test_recorder.c test.h $(SRC)/recorder.c
	$(CC) $(CFLAGS) -o $@ test_recorder.c $(SRC)/recorder.c -lm

test_golden: test_golden.c golden.h $(SRC)/landmarks.c $(SRC)/recognizer.c
	$(CC) $(CFLAGS) -o $@ test_golden.c $(SRC)/landmarks.c $(SRC)/recognizer.c -lm

test: all
	./test_landmarks && ./test_recognizer && ./test_recorder && ./test_golden

clean:
	rm -f test_landmarks test_recognizer test_recorder test_golden
