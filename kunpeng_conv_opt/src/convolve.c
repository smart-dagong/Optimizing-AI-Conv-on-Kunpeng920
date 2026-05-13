#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <arm_neon.h>

static long long diff_ns(struct timespec start, struct timespec end)
{
    return (long long)(end.tv_sec - start.tv_sec) * 1000000000LL +
           (long long)(end.tv_nsec - start.tv_nsec);
}

static void matrix_mul_asm(float *a, float *b, float *c)
{
    __asm__ __volatile__(
        "ld1 {v0.4s}, [%0]\n"
        "add %0, %0, #24\n"
        "ld1 {v1.4s}, [%0]\n"
        "add %0, %0, #24\n"
        "ld1 {v2.4s}, [%0]\n"

        "ld1 {v3.4s}, [%1], #16\n"
        "ld1 {v4.4s}, [%1], #16\n"
        "ld1 {v5.4s}, [%1]\n"

        "fmul v0.4s, v0.4s, v3.4s\n"
        "fmul v1.4s, v1.4s, v4.4s\n"
        "fmul v2.4s, v2.4s, v5.4s\n"

        "faddp v0.4s, v0.4s, v0.4s\n"
        "faddp s0, v0.2s\n"

        "faddp v1.4s, v1.4s, v1.4s\n"
        "faddp s1, v1.2s\n"

        "faddp v2.4s, v2.4s, v2.4s\n"
        "faddp s2, v2.2s\n"

        "fadd s6, s0, s1\n"
        "fadd s6, s6, s2\n"

        "str s6, [%2]\n"

        : "+r"(a), "+r"(b), "+r"(c)
        :
        : "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6"
    );
}

void convolve(float *a, float *b, float *c)
{
    for (int p = 0; p < 4; p++)
    {
        for (int q = 0; q < 4; q++)
        {
            matrix_mul_asm(a, b, c);
            a++;
            c++;
        }

        a += 2;
    }
}

int main(void)
{
    struct timespec t1, t2;

    float aa[6][6] =
    {
        {-1, -2, -3, -4, -5, -6},
        { 4,  5,  6,  1,  2,  3},
        { 1,  2,  3,  4,  5,  6},
        {-1, -2, -3, -4, -5, -6},
        { 4,  5,  6,  1,  2,  3},
        { 1,  2,  3,  4,  5,  6}
    };

    float bb[3][4] =
    {
        {1, 5, 8, 0},
        {2, 6, 7, 0},
        {3, 7, 6, 0}
    };

    float cc[4][4] = {0};

    float *a = (float *)aa;
    float *b = (float *)bb;
    float *c = (float *)cc;

    clock_gettime(CLOCK_MONOTONIC, &t1);
    convolve(a, b, c);
    clock_gettime(CLOCK_MONOTONIC, &t2);

    printf("simd convolve time is %lld ns\n", diff_ns(t1, t2));

    for (int i = 0; i < 4; i++)
    {
        for (int j = 0; j < 4; j++)
        {
            printf("%.2f ", cc[i][j]);
        }
        printf("\n");
    }

    return 0;
}
