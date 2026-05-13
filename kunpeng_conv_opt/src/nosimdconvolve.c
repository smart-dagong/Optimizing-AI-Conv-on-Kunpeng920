#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static long long diff_ns(struct timespec start, struct timespec end)
{
    return (long long)(end.tv_sec - start.tv_sec) * 1000000000LL +
           (long long)(end.tv_nsec - start.tv_nsec);
}

void convolution(float image[6][6], float kernel[3][3], float result[4][4])
{
    int offset = 1;

    for (int i = offset; i < 6 - offset; i++)
    {
        for (int j = offset; j < 6 - offset; j++)
        {
            float sum = 0.0f;

            for (int ki = 0; ki < 3; ki++)
            {
                for (int kj = 0; kj < 3; kj++)
                {
                    sum += image[i + ki - offset][j + kj - offset] * kernel[ki][kj];
                }
            }

            result[i - 1][j - 1] = sum;
        }
    }
}

int main(void)
{
    float image[6][6] =
    {
        {-1, -2, -3, -4, -5, -6},
        { 4,  5,  6,  1,  2,  3},
        { 1,  2,  3,  4,  5,  6},
        {-1, -2, -3, -4, -5, -6},
        { 4,  5,  6,  1,  2,  3},
        { 1,  2,  3,  4,  5,  6}
    };

    float kernel[3][3] =
    {
        {1, 5, 8},
        {2, 6, 7},
        {3, 7, 6}
    };

    float result[4][4] = {0};

    struct timespec t1, t2;

    clock_gettime(CLOCK_MONOTONIC, &t1);
    convolution(image, kernel, result);
    clock_gettime(CLOCK_MONOTONIC, &t2);

    printf("Convolution result:\n");

    for (int i = 0; i < 4; i++)
    {
        for (int j = 0; j < 4; j++)
        {
            printf("%.2f ", result[i][j]);
        }
        printf("\n");
    }

    printf("nosimd convolution time is %lld ns\n", diff_ns(t1, t2));

    return 0;
}
