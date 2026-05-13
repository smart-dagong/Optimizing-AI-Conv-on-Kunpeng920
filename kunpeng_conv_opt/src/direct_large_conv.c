#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DEFAULT_H 4096
#define DEFAULT_W 4096
#define DEFAULT_REPEAT 3

double now_sec()
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

void fill_input(float *input, int h, int w)
{
    for (int i = 0; i < h * w; i++)
    {
        input[i] = (float)((i * 13 + 7) % 256) / 255.0f;
    }
}

double checksum(float *output, int size)
{
    double sum = 0.0;

    for (int i = 0; i < size; i += 97)
    {
        sum += output[i];
    }

    return sum;
}

void conv3x3_direct(float *input, float *kernel, float *output, int h, int w)
{
    int out_h = h - 2;
    int out_w = w - 2;

    for (int y = 1; y < h - 1; y++)
    {
        for (int x = 1; x < w - 1; x++)
        {
            float sum = 0.0f;

            sum += input[(y - 1) * w + (x - 1)] * kernel[0];
            sum += input[(y - 1) * w + (x + 0)] * kernel[1];
            sum += input[(y - 1) * w + (x + 1)] * kernel[2];

            sum += input[(y + 0) * w + (x - 1)] * kernel[3];
            sum += input[(y + 0) * w + (x + 0)] * kernel[4];
            sum += input[(y + 0) * w + (x + 1)] * kernel[5];

            sum += input[(y + 1) * w + (x - 1)] * kernel[6];
            sum += input[(y + 1) * w + (x + 0)] * kernel[7];
            sum += input[(y + 1) * w + (x + 1)] * kernel[8];

            output[(y - 1) * out_w + (x - 1)] = sum;
        }
    }
}

int main(int argc, char **argv)
{
    int h = DEFAULT_H;
    int w = DEFAULT_W;
    int repeat = DEFAULT_REPEAT;

    if (argc >= 2)
    {
        h = atoi(argv[1]);
    }

    if (argc >= 3)
    {
        w = atoi(argv[2]);
    }

    if (argc >= 4)
    {
        repeat = atoi(argv[3]);
    }

    int out_h = h - 2;
    int out_w = w - 2;

    size_t input_bytes = (size_t)h * w * sizeof(float);
    size_t output_bytes = (size_t)out_h * out_w * sizeof(float);

    float *input = NULL;
    float *output = NULL;

    posix_memalign((void **)&input, 64, input_bytes);
    posix_memalign((void **)&output, 64, output_bytes);

    if (input == NULL || output == NULL)
    {
        printf("Memory allocation failed.\n");
        free(input);
        free(output);
        return 1;
    }

    float kernel[9] =
    {
         0.0f, -1.0f,  0.0f,
        -1.0f,  5.0f, -1.0f,
         0.0f, -1.0f,  0.0f
    };

    fill_input(input, h, w);
    memset(output, 0, output_bytes);

    // 预热一次，减少第一次运行带来的缓存和缺页影响
    conv3x3_direct(input, kernel, output, h, w);

    double start = now_sec();

    for (int r = 0; r < repeat; r++)
    {
        conv3x3_direct(input, kernel, output, h, w);
    }

    double end = now_sec();

    double avg_time = (end - start) / repeat;
    double cs = checksum(output, out_h * out_w);

    printf("Direct 3x3 convolution baseline\n");
    printf("Input size:  %d x %d\n", h, w);
    printf("Output size: %d x %d\n", out_h, out_w);
    printf("Repeat:      %d\n", repeat);
    printf("Average time: %.6f s\n", avg_time);
    printf("Checksum:     %.6f\n", cs);

    free(input);
    free(output);

    return 0;
}
