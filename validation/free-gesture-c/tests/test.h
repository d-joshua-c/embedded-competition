#ifndef TEST_H
#define TEST_H

#include <stdio.h>

#define RUN_TEST(name) \
    do { \
        printf("  %s ...", #name); \
        name(); \
        printf(" PASS\n"); \
    } while (0)

#endif
