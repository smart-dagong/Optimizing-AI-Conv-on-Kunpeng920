#include <stdio.h>
#include <time.h>
#include <arm_neon.h>

#define SIZE 15
#define K 0.04f

static long long diff_ns(struct timespec start, struct timespec end)
{
    return (long long)(end.tv_sec - start.tv_sec) * 1000000000LL +
           (long long)(end.tv_nsec - start.tv_nsec);
}

void init_img(float img[SIZE][SIZE])
{
    float tmp[SIZE][SIZE] =
    {
        {50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50},
        {50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50},
        {50, 50, 200,200,200,200, 50, 50, 50, 50, 50, 50, 50, 50, 50},
        {50, 50, 200,200,200,200, 50, 50, 50, 50, 50, 50, 50, 50, 50},
        {50, 50, 200,200,200,200, 50, 50, 50, 50, 50, 50, 50, 50, 50},
        {50, 50, 200,200,200,200, 50, 50, 50, 50, 50, 50, 50, 50, 50},
        {50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50},
        {50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50},
        {50, 50, 50, 50, 50, 50, 50, 50, 200,200,200,200, 50, 50, 50},
        {50, 50, 50, 50, 50, 50, 50, 50, 200,200,200,200, 50, 50, 50},
        {50, 50, 50, 50, 50, 50, 50, 50, 200,200,200,200, 50, 50, 50},
        {50, 50, 50, 50, 50, 50, 50, 50, 200,200,200,200, 50, 50, 50},
        {50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50},
        {50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50},
        {50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50}
    };

    for (int i = 0; i < SIZE; i++)
    {
        for (int j = 0; j < SIZE; j++)
        {
            img[i][j] = tmp[i][j];
        }
    }
}

void clear_float(float a[SIZE][SIZE])
{
    for (int i = 0; i < SIZE; i++)
    {
        for (int j = 0; j < SIZE; j++)
        {
            a[i][j] = 0.0f;
        }
    }
}

void clear_int(int a[SIZE][SIZE])
{
    for (int i = 0; i < SIZE; i++)
    {
        for (int j = 0; j < SIZE; j++)
        {
            a[i][j] = 0;
        }
    }
}

void print_corners(const char *name, int corners[SIZE][SIZE])
{
    printf("%s:\n", name);

    for (int i = 0; i < SIZE; i++)
    {
        for (int j = 0; j < SIZE; j++)
        {
            printf("%2d ", corners[i][j]);
        }
        printf("\n");
    }

    printf("\n");
}

void convolve_scalar(float src[SIZE][SIZE], float kernel[3][3], float dst[SIZE][SIZE])
{
    for (int i = 1; i < SIZE - 1; i++)
    {
        for (int j = 1; j < SIZE - 1; j++)
        {
            float sum = 0.0f;

            for (int m = -1; m <= 1; m++)
            {
                for (int n = -1; n <= 1; n++)
                {
                    sum += src[i + m][j + n] * kernel[1 + m][1 + n];
                }
            }

            dst[i][j] = sum;
        }
    }
}

static void matrix_mul_asm_stride(float *a, float *b, float *c, long stride)
{
    __asm__ __volatile__(
        "ld1 {v0.4s}, [%0]\n"
        "add %0, %0, %3\n"
        "ld1 {v1.4s}, [%0]\n"
        "add %0, %0, %3\n"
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
        : "r"(stride)
        : "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6"
    );
}

void pad_kernel(float kernel3[3][3], float kernel4[3][4])
{
    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            kernel4[i][j] = kernel3[i][j];
        }

        kernel4[i][3] = 0.0f;
    }
}

void convolve_simd(float src[SIZE][SIZE], float kernel3[3][3], float dst[SIZE][SIZE])
{
    float kernel4[3][4];
    pad_kernel(kernel3, kernel4);

    long stride = SIZE * sizeof(float);

    for (int i = 1; i < SIZE - 1; i++)
    {
        for (int j = 1; j < SIZE - 1; j++)
        {
            matrix_mul_asm_stride(&src[i - 1][j - 1], (float *)kernel4, &dst[i][j], stride);
        }
    }
}

void harris_common(float Ix[SIZE][SIZE], float Iy[SIZE][SIZE], int corners[SIZE][SIZE])
{
    float Ix2[SIZE][SIZE] = {0};
    float Iy2[SIZE][SIZE] = {0};
    float Ixy[SIZE][SIZE] = {0};

    float Sx2[SIZE][SIZE] = {0};
    float Sy2[SIZE][SIZE] = {0};
    float Sxy[SIZE][SIZE] = {0};

    float harris[SIZE][SIZE] = {0};

    float gaussian[3][3] =
    {
        {1, 2, 1},
        {2, 4, 2},
        {1, 2, 1}
    };

    float gsum = 0.0f;

    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            gsum += gaussian[i][j];
        }
    }

    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            gaussian[i][j] /= gsum;
        }
    }

    for (int i = 0; i < SIZE; i++)
    {
        for (int j = 0; j < SIZE; j++)
        {
            Ix2[i][j] = Ix[i][j] * Ix[i][j];
            Iy2[i][j] = Iy[i][j] * Iy[i][j];
            Ixy[i][j] = Ix[i][j] * Iy[i][j];
        }
    }

    convolve_scalar(Ix2, gaussian, Sx2);
    convolve_scalar(Iy2, gaussian, Sy2);
    convolve_scalar(Ixy, gaussian, Sxy);

    for (int i = 0; i < SIZE; i++)
    {
        for (int j = 0; j < SIZE; j++)
        {
            float det = Sx2[i][j] * Sy2[i][j] - Sxy[i][j] * Sxy[i][j];
            float trace = Sx2[i][j] + Sy2[i][j];

            harris[i][j] = det - K * trace * trace;
        }
    }

    float max_r = 0.0f;

    for (int i = 0; i < SIZE; i++)
    {
        for (int j = 0; j < SIZE; j++)
        {
            if (harris[i][j] > max_r)
            {
                max_r = harris[i][j];
            }
        }
    }

    float threshold = max_r * 0.1f;

    for (int i = 1; i < SIZE - 1; i++)
    {
        for (int j = 1; j < SIZE - 1; j++)
        {
            if (harris[i][j] < threshold)
            {
                continue;
            }

            int is_max = 1;

            for (int m = -1; m <= 1 && is_max; m++)
            {
                for (int n = -1; n <= 1 && is_max; n++)
                {
                    if (m == 0 && n == 0)
                    {
                        continue;
                    }

                    if (harris[i][j] <= harris[i + m][j + n])
                    {
                        is_max = 0;
                    }
                }
            }

            corners[i][j] = is_max ? 1 : 0;
        }
    }
}

void run_harris_scalar(void)
{
    float img[SIZE][SIZE];
    float Ix[SIZE][SIZE] = {0};
    float Iy[SIZE][SIZE] = {0};
    int corners[SIZE][SIZE] = {0};

    float sobel_x[3][3] =
    {
        {-1, 0, 1},
        {-2, 0, 2},
        {-1, 0, 1}
    };

    float sobel_y[3][3] =
    {
        {-1, -2, -1},
        { 0,  0,  0},
        { 1,  2,  1}
    };

    init_img(img);

    struct timespec t1, t2;

    clock_gettime(CLOCK_MONOTONIC, &t1);

    convolve_scalar(img, sobel_x, Ix);
    convolve_scalar(img, sobel_y, Iy);
    harris_common(Ix, Iy, corners);

    clock_gettime(CLOCK_MONOTONIC, &t2);

    print_corners("NoSIMD Harris corner result (1 = corner)", corners);
    printf("NoSIMD corner detection time is %lld ns\n\n", diff_ns(t1, t2));
}

void run_harris_simd(void)
{
    float img[SIZE][SIZE];
    float Ix[SIZE][SIZE] = {0};
    float Iy[SIZE][SIZE] = {0};
    int corners[SIZE][SIZE] = {0};

    float sobel_x[3][3] =
    {
        {-1, 0, 1},
        {-2, 0, 2},
        {-1, 0, 1}
    };

    float sobel_y[3][3] =
    {
        {-1, -2, -1},
        { 0,  0,  0},
        { 1,  2,  1}
    };

    init_img(img);

    struct timespec t1, t2;

    clock_gettime(CLOCK_MONOTONIC, &t1);

    convolve_simd(img, sobel_x, Ix);
    convolve_simd(img, sobel_y, Iy);
    harris_common(Ix, Iy, corners);

    clock_gettime(CLOCK_MONOTONIC, &t2);

    print_corners("SIMD Harris corner result (1 = corner)", corners);
    printf("SIMD corner detection time is %lld ns\n\n", diff_ns(t1, t2));
}

int main(void)
{
    run_harris_scalar();
    run_harris_simd();

    return 0;
}
